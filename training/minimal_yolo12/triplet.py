"""Object-versus-background triplets from an unmodified YOLO Detect input."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict

import torch
import torch.nn.functional as F
from torchvision.ops import roi_align


def _intersection(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _feature_roi(image_id: int, box: tuple[float, ...], width: int, height: int) -> tuple[float, ...]:
    """Map an augmented-image normalized xyxy box into Detect-input feature pixels."""
    return image_id, box[0] * width, box[1] * height, box[2] * width, box[3] * height


def _background_box(
    anchor: tuple[float, ...], all_gt: list[tuple[float, ...]], key: str, valid_mask: torch.Tensor,
    max_attempts: int = 81,
) -> tuple[float, ...] | None:
    """Take a reproducible GT-free crop wholly inside the augmented image region."""
    width = min(max(anchor[2] - anchor[0], 0.04), 0.25)
    height = min(max(anchor[3] - anchor[1], 0.04), 0.25)
    positions = [(x / 10, y / 10) for y in range(1, 10) for x in range(1, 10)]
    start = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=4).digest(), "little") % len(positions)
    for offset in range(min(max_attempts, len(positions))):
        cx, cy = positions[(start + offset) % len(positions)]
        box = (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
        if min(box) < 0 or box[2] > 1 or box[3] > 1:
            continue
        if any(_intersection(box, gt) > 0 for gt in all_gt):
            continue
        image_h, image_w = valid_mask.shape[-2:]
        # The one-pixel guard also excludes interpolation along transformed padding edges.
        x1, y1 = max(0, math.floor(box[0] * image_w) - 1), max(0, math.floor(box[1] * image_h) - 1)
        x2, y2 = min(image_w, math.ceil(box[2] * image_w) + 1), min(image_h, math.ceil(box[3] * image_h) + 1)
        crop = valid_mask[y1:y2, x1:x2]
        if crop.numel() >= 4 and bool(crop.all()):
            return box
    return None


def object_triplet_loss(
    features: torch.Tensor, batch: dict, margin: float, roi_size: int = 3,
    aligned: bool = True, max_background_attempts: int = 81,
) -> tuple[torch.Tensor, int, dict[str, int]]:
    """ROIAlign -> GAP -> unit vectors; same-image/same-class pairs only."""
    image_ids = batch["batch_idx"].view(-1).tolist()
    class_ids = batch["cls"].view(-1).tolist()
    xywh = batch["bboxes"].tolist()
    by_image: dict[int, list[int]] = defaultdict(list)
    boxes: list[tuple[float, float, float, float]] = []
    for i, (image_id, (cx, cy, w, h)) in enumerate(zip(image_ids, xywh)):
        by_image[int(image_id)].append(i)
        boxes.append(
            (max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2))
        )

    rois = []
    if "valid_mask" not in batch:
        raise ValueError("Triplet training requires a valid_mask from the augmented data loader")
    valid_masks = batch["valid_mask"]
    if valid_masks.shape[0] != features.shape[0] or valid_masks.ndim != 3:
        raise ValueError("valid_mask must have shape [B,H,W]")
    valid_images = set()
    image_paths = batch.get("im_file", [])
    height, width = features.shape[-2:]
    for image_id, indices in by_image.items():
        valid = [i for i in indices if boxes[i][2] > boxes[i][0] and boxes[i][3] > boxes[i][1]]
        all_gt = [boxes[i] for i in valid]
        for anchor in valid:
            positives = [
                i for i in valid
                if i != anchor and class_ids[i] == class_ids[anchor]
                and any(abs(a - b) > 1e-6 for a, b in zip(boxes[i], boxes[anchor]))
            ]
            if not positives:
                continue
            positive = positives[0]
            path = image_paths[image_id] if image_id < len(image_paths) else str(image_id)
            background = _background_box(boxes[anchor], all_gt, f"{path}:{anchor}", valid_masks[image_id], max_background_attempts)
            if background is None:
                continue
            valid_images.add(image_id)
            for box in (boxes[anchor], boxes[positive], background):
                rois.append(_feature_roi(image_id, box, width, height))

    count = len(rois) // 3
    if not count:
        return features.sum() * 0.0, 0, {"valid_images": 0, "violating_triplets": 0}
    with torch.autocast(device_type=features.device.type, enabled=False):
        roi_tensor = torch.tensor(rois, device=features.device, dtype=torch.float32)
        pooled = roi_align(features.float(), roi_tensor, output_size=(roi_size, roi_size),
                           spatial_scale=1.0, aligned=aligned).mean((-1, -2))
        z = F.normalize(pooled, p=2, dim=1, eps=1e-12).view(count, 3, -1)
    positive_distance = torch.linalg.vector_norm(z[:, 0] - z[:, 1], dim=1)
    negative_distance = torch.linalg.vector_norm(z[:, 0] - z[:, 2], dim=1)
    hinge = positive_distance - negative_distance + margin
    violating = int((hinge > 0).sum().item())
    return hinge.clamp_min(0).mean(), count, {"valid_images": len(valid_images), "violating_triplets": violating}
