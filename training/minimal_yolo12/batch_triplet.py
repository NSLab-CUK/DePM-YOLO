"""Batch-level same-class positives, with other-class GT and safe background negatives."""

from dataclasses import dataclass
import re

import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

from .triplet import _background_box, _feature_roi


@dataclass(frozen=True)
class BatchTripletPlan:
    rois: tuple
    image_ids: tuple
    class_ids: tuple
    positive_mask: torch.Tensor
    negative_mask: torch.Tensor
    num_classes: int


def _image_family(path):
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return re.sub(r"_gn\d+$", "", name)


def build_batch_triplet_plan(batch, max_background_attempts=81, num_classes=4):
    """Sample geometry once for all scales, using only the current training batch."""
    masks = batch.get("valid_mask")
    batch_size = len(batch["img"])
    if masks is None or masks.ndim != 3 or masks.shape[0] != batch_size:
        raise ValueError("Batch Triplet requires valid_mask with shape [B,H,W]")
    ids = batch["batch_idx"].view(-1).tolist()
    classes = batch["cls"].view(-1).tolist()
    xywh = batch["bboxes"].reshape(-1, 4).tolist()
    if not len(ids) == len(classes) == len(xywh):
        raise ValueError("GT image IDs, classes, and boxes must have equal lengths")
    paths = batch.get("im_file", [])
    image_ids, class_ids, boxes, families = [], [], [], []
    for image_id, cls, (cx, cy, width, height) in zip(ids, classes, xywh):
        if image_id != int(image_id) or not 0 <= image_id < batch_size:
            raise ValueError("GT image ID is outside the batch")
        if cls != int(cls) or not 0 <= cls < num_classes:
            raise ValueError("GT class is outside the configured class range")
        box = (max(0., cx-width/2), max(0., cy-height/2), min(1., cx+width/2), min(1., cy+height/2))
        if not box[2] > box[0] or not box[3] > box[1]:
            continue
        image_id = int(image_id)
        image_ids.append(image_id)
        class_ids.append(int(cls))
        boxes.append(box)
        families.append(_image_family(paths[image_id]) if image_id < len(paths) else f"image:{image_id}")
    count = len(boxes)
    rois = [(image_id, box) for image_id, box in zip(image_ids, boxes)]
    background_indices = {}
    for index, (image_id, box) in enumerate(zip(image_ids, boxes)):
        all_gt = [b for j, b in zip(image_ids, boxes) if j == image_id]
        path = paths[image_id] if image_id < len(paths) else str(image_id)
        background = _background_box(box, all_gt, f"{path}:{index}", masks[image_id], max_background_attempts)
        if background is not None:
            background_indices[index] = len(rois)
            rois.append((image_id, background))
    positive = torch.zeros(count, len(rois), dtype=torch.bool)
    negative = torch.zeros_like(positive)
    for anchor in range(count):
        # Prefer a genuinely different scan; Gaussian copies of one BSCAN are
        # excluded as cross-image positives. Distinct same-image GT is a fallback.
        cross = [i for i in range(count) if class_ids[i] == class_ids[anchor]
                 and image_ids[i] != image_ids[anchor] and families[i] != families[anchor]]
        same_image = [i for i in range(count) if class_ids[i] == class_ids[anchor]
                      and image_ids[i] == image_ids[anchor]
                      and any(abs(a-b) > 1e-6 for a, b in zip(boxes[i], boxes[anchor]))]
        positive[anchor, cross or same_image] = True
        negatives = [i for i in range(count) if class_ids[i] != class_ids[anchor]]
        negative[anchor, negatives] = True
        if anchor in background_indices:
            negative[anchor, background_indices[anchor]] = True
    return BatchTripletPlan(tuple(rois), tuple(image_ids), tuple(class_ids), positive, negative, num_classes)


def batch_object_triplet_loss(features, batch, margin, roi_size=3, aligned=True,
                              max_background_attempts=81, plan=None, num_classes=4):
    """One batch-hard triplet per eligible GT; ordinary mean including zero hinges."""
    plan = plan if plan is not None else build_batch_triplet_plan(batch, max_background_attempts, num_classes)
    info = dict(valid_images=0, violating_triplets=0, positive_cross_image=0,
                negative_gt=0, negative_background=0)
    for cls in range(plan.num_classes):
        info.update({f"class_{cls}_triplets": 0, f"class_{cls}_violating_triplets": 0,
                     f"class_{cls}_valid_images": 0})
    eligible = plan.positive_mask.any(1) & plan.negative_mask.any(1)
    anchors = eligible.nonzero().flatten().tolist()
    if not anchors:
        return features.sum() * 0., 0, info
    height, width = features.shape[-2:]
    with torch.autocast(device_type=features.device.type, enabled=False):
        rois = features.new_tensor([_feature_roi(i, box, width, height) for i, box in plan.rois], dtype=torch.float32)
        embeddings = roi_align(features.float(), rois, (roi_size, roi_size), spatial_scale=1., aligned=aligned).mean((-1, -2))
        embeddings = F.normalize(embeddings, p=2, dim=1, eps=1e-12)
        distances = torch.cdist(embeddings[anchors], embeddings, p=2, compute_mode="donot_use_mm_for_euclid_dist")
        positive = plan.positive_mask[anchors].to(features.device)
        negative = plan.negative_mask[anchors].to(features.device)
        dp, pi = distances.masked_fill(~positive, -torch.inf).max(1)
        dn, ni = distances.masked_fill(~negative, torch.inf).min(1)
        hinge = (dp - dn + margin).clamp_min(0.)
        loss = hinge.mean()
    violating = (hinge.detach() > 0).cpu().tolist()
    positive_ids, negative_ids = pi.detach().cpu().tolist(), ni.detach().cpu().tolist()
    valid_images = set()
    for anchor, pos, neg, violation in zip(anchors, positive_ids, negative_ids, violating):
        cls = plan.class_ids[anchor]
        valid_images.add(plan.image_ids[anchor])
        info[f"class_{cls}_triplets"] += 1
        info[f"class_{cls}_violating_triplets"] += int(violation)
        info["positive_cross_image"] += int(plan.image_ids[anchor] != plan.image_ids[pos])
        info["negative_gt"] += int(neg < len(plan.class_ids))
        info["negative_background"] += int(neg >= len(plan.class_ids))
    for cls in range(plan.num_classes):
        info[f"class_{cls}_valid_images"] = len({plan.image_ids[i] for i in anchors if plan.class_ids[i] == cls})
    info["valid_images"] = len(valid_images)
    info["violating_triplets"] = sum(violating)
    return loss, len(anchors), info
