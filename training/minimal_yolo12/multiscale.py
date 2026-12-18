"""Opt-in multi-scale Triplet loss with detection-priority feature gradients."""

from dataclasses import dataclass
import math

import torch

from ultralytics.nn.tasks import DetectionModel

from .model import TripletConfig, TripletDetectionModel, register_projection_correction
from .triplet import object_triplet_loss
from .batch_triplet import build_batch_triplet_plan, batch_object_triplet_loss


@dataclass(frozen=True)
class MultiScaleTripletConfig(TripletConfig):
    feature_scales: tuple[str, ...] = ("P3", "P4", "P5")
    scale_weights: tuple[float, ...] = ()
    max_aux_grad_ratio: float | None = 1.0
    sampling: str = "same_image"
    gradient_reference_floor: float = 0.0
    per_level_cap_ratios: tuple[float, ...] = ()
    projection_epsilon: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        scales = tuple(self.feature_scales)
        if not scales or len(set(scales)) != len(scales) or any(s not in {"P3", "P4", "P5"} for s in scales):
            raise ValueError("feature_scales must contain distinct P3/P4/P5 names")
        weights = tuple(self.scale_weights) or (1.0,) * len(scales)
        if len(weights) != len(scales) or any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("scale_weights must be finite, nonnegative, and match feature_scales")
        total = sum(weights)
        if not math.isfinite(total) or total <= 0:
            raise ValueError("scale_weights must have a finite positive sum")
        if any(not math.isfinite(v) for v in (self.weight, self.margin, self.warmup_epochs)):
            raise ValueError("Triplet weight, margin, and warm-up must be finite")
        if self.max_aux_grad_ratio is not None and (
            not math.isfinite(self.max_aux_grad_ratio) or self.max_aux_grad_ratio < 0
        ):
            raise ValueError("max_aux_grad_ratio must be null or finite and nonnegative")
        if self.sampling not in {"same_image", "batch_hard"}:
            raise ValueError("sampling must be same_image or batch_hard")
        if not math.isfinite(self.gradient_reference_floor) or not 0 <= self.gradient_reference_floor <= 1:
            raise ValueError("gradient_reference_floor must be finite and between zero and one")
        cap_ratios = tuple(self.per_level_cap_ratios)
        if cap_ratios and (len(cap_ratios) != len(scales) or any(
            not math.isfinite(ratio) or ratio < 0 for ratio in cap_ratios
        )):
            raise ValueError("per_level_cap_ratios must be finite, nonnegative, and match feature_scales")
        if not math.isfinite(self.projection_epsilon) or self.projection_epsilon < 0:
            raise ValueError("projection_epsilon must be finite and nonnegative")
        object.__setattr__(self, "per_level_cap_ratios", cap_ratios)
        object.__setattr__(self, "feature_scales", scales)
        object.__setattr__(self, "scale_weights", tuple(w / total for w in weights))


def _empty_gradient_stats():
    return dict(det_norm=0.0, tri_norm_before=0.0, tri_norm_after=0.0,
                 weighted_tri_det_norm_ratio=0.0, aux_det_norm_ratio_after=0.0,
                 dot_before=0.0, dot_after=0.0, cos_before=0.0, cos_after=0.0,
                 gradient_pair=0, conflict=0, projected=0, capped=0,
                 correction_applied=0, nonfinite_gradient_pair=0, norm_cap_factor=1.0,
                 reference_det_norm=0.0, reference_floor_used=0, aux_reference_norm_ratio_after=0.0,
                 global_norm_cap_factor=1.0, global_capped=0)


def adjust_auxiliary_gradient(
    gd, ga, projection=True, max_ratio=None, reference_norm=None, *,
    norm_budget=None, projection_epsilon=0.0,
):
    """Project conflicts, then cap the weighted auxiliary norm relative to detection."""
    gd, ga = gd.detach().float(), ga.detach().float()
    stats = _empty_gradient_stats()
    if not bool(torch.isfinite(gd).all() and torch.isfinite(ga).all()):
        stats["nonfinite_gradient_pair"] = 1
        return ga, stats
    dn, an = torch.linalg.vector_norm(gd), torch.linalg.vector_norm(ga)
    dot = torch.sum(gd * ga)
    if not bool(torch.isfinite(dn) and torch.isfinite(an) and torch.isfinite(dot)):
        stats["nonfinite_gradient_pair"] = 1
        return ga, stats
    stats.update(det_norm=float(dn), tri_norm_before=float(an),
                 weighted_tri_det_norm_ratio=float(an / (dn + 1e-12)), dot_before=float(dot))
    reference = dn if reference_norm is None else torch.maximum(dn, dn.new_tensor(reference_norm))
    if not bool(torch.isfinite(reference)) or reference < 0:
        raise ValueError("Gradient reference norm must be finite and nonnegative")
    stats.update(reference_det_norm=float(reference), reference_floor_used=int(reference > dn))
    stats["gradient_pair"] = int(dn > 1e-12 and an > 1e-12)
    if stats["gradient_pair"]:
        stats["cos_before"] = float(dot / (dn * an))
        stats["conflict"] = int(dot < 0)
    adjusted = ga
    if projection and stats["gradient_pair"] and dot < 0:
        # Normalize first: adding epsilon to ||gd||^2 leaves a substantial
        # opposing component when P5's detection gradient is small but usable.
        if projection_epsilon:
            adjusted = ga - dot / (dn.square() + projection_epsilon) * gd
        else:
            direction = gd / dn
            adjusted = ga - torch.sum(ga * direction) * direction
        stats["projected"] = 1
    norm = torch.linalg.vector_norm(adjusted)
    budget = norm_budget if norm_budget is not None else (max_ratio * reference if max_ratio is not None else None)
    if budget is not None and norm > budget:
        factor = budget / norm
        adjusted = adjusted * factor
        stats.update(capped=1, norm_cap_factor=float(factor))
    after_norm = torch.linalg.vector_norm(adjusted)
    after_dot = torch.sum(gd * adjusted)
    stats.update(tri_norm_after=float(after_norm), dot_after=float(after_dot),
                 aux_det_norm_ratio_after=float(after_norm / (dn + 1e-12)),
                 aux_reference_norm_ratio_after=float(after_norm / (reference + 1e-12)))
    if dn > 1e-12 and after_norm > 1e-12:
        stats["cos_after"] = float(after_dot / (dn * after_norm))
    stats["correction_applied"] = int(stats["projected"] or stats["capped"])
    return adjusted, stats


def adjust_multiscale_gradients(det_grads, aux_grads, config):
    """Apply per-level projection and clipping followed by the joint norm cap."""
    usable = all(bool(torch.isfinite(g).all()) for g in det_grads)
    global_det_norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in det_grads]))
    usable = usable and bool(torch.isfinite(global_det_norm))
    size = sum(g.numel() for g in det_grads)
    floor = getattr(config, "gradient_reference_floor", 0.0)
    adjusted, rows = [], []
    level_ratios = getattr(config, "per_level_cap_ratios", ())
    projection_epsilon = getattr(config, "projection_epsilon", 0.0)
    for index, (gd, ga) in enumerate(zip(det_grads, aux_grads)):
        reference_floor = float(global_det_norm) * math.sqrt(gd.numel() / size) * floor if usable else None
        budget = level_ratios[index] * global_det_norm if usable and level_ratios else None
        value, stats = adjust_auxiliary_gradient(
            gd, ga, projection=config.projection,
            max_ratio=None if level_ratios else config.max_aux_grad_ratio,
            reference_norm=reference_floor, norm_budget=budget, projection_epsilon=projection_epsilon,
        )
        adjusted.append(value)
        rows.append(stats)
    if usable and not any(row["nonfinite_gradient_pair"] for row in rows) and config.max_aux_grad_ratio is not None:
        global_aux_norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in adjusted]))
        budget = config.max_aux_grad_ratio * global_det_norm
        if global_aux_norm > budget:
            factor = float(budget / global_aux_norm)
            adjusted = [value * factor for value in adjusted]
            for gd, value, row in zip(det_grads, adjusted, rows):
                norm = float(value.norm())
                dot = float(torch.sum(gd * value))
                row.update(global_capped=1, global_norm_cap_factor=factor,
                           capped=1, correction_applied=1, norm_cap_factor=row["norm_cap_factor"] * factor,
                           tri_norm_after=norm, dot_after=dot,
                           aux_det_norm_ratio_after=norm / (row["det_norm"] + 1e-12),
                           aux_reference_norm_ratio_after=norm / (row["reference_det_norm"] + 1e-12),
                           cos_after=dot / (row["det_norm"] * norm) if row["det_norm"] * norm > 1e-12 else 0.)
    return adjusted, rows


class MultiScaleTripletDetectionModel(TripletDetectionModel):
    """Keep the legacy M3 path separate; only explicit multi-scale configs use this."""

    def __init__(self, *args, triplet_config=None, **kwargs):
        config = triplet_config or MultiScaleTripletConfig()
        if not isinstance(config, MultiScaleTripletConfig):
            raise TypeError("MultiScaleTripletConfig required")
        super().__init__(*args, triplet_config=config, **kwargs)
        self._scale_hooks = []

    def finish_backward(self):
        pending = self._scale_hooks
        self._scale_hooks = []
        for handle, _state in pending:
            handle.remove()
        if any(not state["fired"] for _handle, state in pending):
            raise RuntimeError("A multi-scale gradient correction did not run during backward")

    def loss(self, batch, preds=None):
        if not self.training or preds is not None:
            return DetectionModel.loss(self, batch, preds)
        if self._scale_hooks:
            raise RuntimeError("Previous multi-scale hooks survived a backward pass")
        config = self.triplet_config
        captured = []

        def capture(_module, inputs):
            # Sibling identity branches isolate the Detect boundary even when raw
            # PAN features are ancestors of one another (e.g. a DCN-off ablation).
            # Both Detect and Triplet use these exact tensors; no detach occurs.
            boundaries = [feature.view_as(feature) for feature in inputs[0]]
            if len(boundaries) != 3:
                raise RuntimeError("Expected P3/P4/P5 Detect inputs")
            captured.append(tuple(boundaries))
            return (boundaries,)

        capture_handle = self.model[-1].register_forward_pre_hook(capture)
        try:
            detection_loss, loss_items = DetectionModel.loss(self, batch)
        finally:
            capture_handle.remove()
        if len(captured) != 1:
            raise RuntimeError("Expected exactly one Detect forward")
        features = tuple(captured[0][int(name[1:]) - 3] for name in config.feature_scales)
        if any(not feature.requires_grad for feature in features):
            raise RuntimeError("Shared Detect inputs have no gradient path")
        batch_size = batch["img"].shape[0]
        detection_total = detection_loss.sum()
        weight = self._weight()
        self.triplet_step += 1
        losses, scale_stats = [], []
        batch_hard = getattr(config, "sampling", "same_image") == "batch_hard"
        plan = build_batch_triplet_plan(batch, config.max_background_attempts, self.model[-1].nc) if batch_hard else None
        for feature, alpha in zip(features, config.scale_weights):
            loss_function = batch_object_triplet_loss if batch_hard else object_triplet_loss
            extra = {"plan": plan} if batch_hard else {}
            loss, count, info = loss_function(
                feature, batch, config.margin, roi_size=config.roi_size, aligned=config.aligned,
                max_background_attempts=config.max_background_attempts, **extra)
            losses.append(alpha * loss)
            gradient_stats = _empty_gradient_stats()
            scale_stats.append(dict(gradient_stats, triplets=count, triplet_denominator=count,
                                    valid_images=info["valid_images"], violating_triplets=info["violating_triplets"],
                                    triplet_loss=float(loss.detach()), scale_weight=alpha,
                                    weighted_triplet_loss_returned=float(loss.detach()) * batch_size * weight * alpha))
            scale_stats[-1].update({key: value for key, value in info.items()
                                    if key not in {"valid_images", "violating_triplets"}})
        triplet_mean = sum(losses)
        auxiliary_total = weight * batch_size * triplet_mean
        if weight > 0 and any(row["triplets"] for row in scale_stats):
            scale = self.backward_scale
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("GradScaler scale must be finite and positive")
            # Probe all sibling boundaries together, before registering ANY hook.
            det_grads = torch.autograd.grad(scale * detection_total, features, retain_graph=True)
            aux_grads = torch.autograd.grad(scale * auxiliary_total, features, retain_graph=True)
            det_grads = tuple(g.detach().float() / scale for g in det_grads)
            aux_grads = tuple(g.detach().float() / scale for g in aux_grads)
            adjusted, gradient_rows = adjust_multiscale_gradients(det_grads, aux_grads, config)
            corrections = []
            for feature, ga, value, gradient_stats, row in zip(features, aux_grads, adjusted, gradient_rows, scale_stats):
                row.update(gradient_stats)
                if row["correction_applied"]:
                    corrections.append((feature, ga, value))
            try:
                for feature, ga, value in corrections:
                    self._scale_hooks.append(register_projection_correction(feature, ga, value, 1.0, scale))
            except Exception:
                for handle, _state in self._scale_hooks:
                    handle.remove()
                self._scale_hooks = []
                raise
        self.last_aux = self._aggregate_stats(scale_stats, batch_size, weight, detection_total, triplet_mean)
        if not any(row["triplets"] for row in scale_stats) or weight == 0:
            return detection_total, loss_items
        return detection_total + auxiliary_total, loss_items

    def _aggregate_stats(self, rows, batch_size, weight, detection_total, triplet_mean):
        # Counts are scale-triplet evaluations; valid_images counts images once.
        stats = dict(batch_size=batch_size, lambda_eff=weight, scale_count=len(rows),
                     valid_images=max(row["valid_images"] for row in rows),
                     triplet_loss=float(triplet_mean.detach()),
                     detection_loss_returned=float(detection_total.detach()),
                     weighted_triplet_loss_returned=sum(row["weighted_triplet_loss_returned"] for row in rows),
                     detection_loss_per_image=float(detection_total.detach()) / batch_size,
                     weighted_triplet_loss_per_image=weight * float(triplet_mean.detach()))
        for key in ("triplets", "triplet_denominator", "violating_triplets", "dot_before", "dot_after"):
            stats[key] = sum(row[key] for row in rows)
        for key in ("gradient_pair", "conflict", "projected", "capped", "correction_applied", "nonfinite_gradient_pair", "global_capped"):
            stats[key] = int(any(row[key] for row in rows))
        for key in ("det_norm", "tri_norm_before", "tri_norm_after"):
            stats[key] = math.sqrt(sum(row[key] ** 2 for row in rows))
        stats["weighted_tri_det_norm_ratio"] = stats["tri_norm_before"] / (stats["det_norm"] + 1e-12)
        stats["aux_det_norm_ratio_after"] = stats["tri_norm_after"] / (stats["det_norm"] + 1e-12)
        for suffix in ("before", "after"):
            denom = stats["det_norm"] * stats[f"tri_norm_{suffix}"]
            stats[f"cos_{suffix}"] = stats[f"dot_{suffix}"] / denom if denom > 1e-12 else 0.0
        stats["global_norm_cap_factor"] = min(row["global_norm_cap_factor"] for row in rows)
        if getattr(self.triplet_config, "sampling", "same_image") == "batch_hard":
            for key in ("positive_cross_image", "negative_gt", "negative_background"):
                stats[key] = sum(row[key] for row in rows)
            for key in rows[0]:
                if key.startswith("class_"):
                    reducer = max if key.endswith("_valid_images") else sum
                    stats[key] = reducer(row[key] for row in rows)
        for name, row in zip(self.triplet_config.feature_scales, rows):
            stats.update({f"{name.lower()}_{key}": value for key, value in row.items()})
        return stats
