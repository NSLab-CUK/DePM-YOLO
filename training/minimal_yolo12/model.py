"""Standard YOLO12 graph with a training-only object triplet loss."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ultralytics.nn.modules import Detect
from ultralytics.nn.tasks import DetectionModel

from .triplet import object_triplet_loss
from .dcn import DCNConfig, attach_dcn


def projected_auxiliary_gradient(
    detection_gradient: torch.Tensor, auxiliary_gradient: torch.Tensor, eps: float = 1e-12
) -> tuple[torch.Tensor, bool]:
    """Project the whole-batch auxiliary gradient at one shared feature tensor."""
    gd, ga = detection_gradient.float(), auxiliary_gradient.float()
    gd_norm_sq = torch.sum(gd * gd)
    ga_norm_sq = torch.sum(ga * ga)
    if gd_norm_sq <= eps or ga_norm_sq <= eps:
        return ga, False
    dot = torch.sum(gd * ga)
    if dot >= 0:
        return ga, False
    return ga - dot / (gd_norm_sq + eps) * gd, True


def register_projection_correction(
    feature: torch.Tensor,
    original_auxiliary_gradient: torch.Tensor,
    projected_auxiliary_gradient_value: torch.Tensor,
    weight: float,
    backward_scale: float = 1.0,
):
    """Add only the missing scaled correction during the final backward."""
    state = {"fired": False}
    correction = weight * backward_scale * (projected_auxiliary_gradient_value - original_auxiliary_gradient)

    def correct(incoming):
        state["fired"] = True
        return incoming + correction.to(dtype=incoming.dtype)

    return feature.register_hook(correct), state


@dataclass(frozen=True)
class TripletConfig:
    feature_scale: str = "P3"
    margin: float = 0.2
    weight: float = 0.10
    warmup_epochs: int = 5
    projection: bool = False
    roi_size: int = 3
    aligned: bool = True
    max_background_attempts: int = 81

    def __post_init__(self):
        if self.feature_scale not in {"P3", "P4", "P5"}:
            raise ValueError("feature_scale must be P3, P4, or P5")
        if self.margin < 0 or self.weight < 0 or self.warmup_epochs < 0:
            raise ValueError("margin, weight, and warmup_epochs must be nonnegative")
        if self.roi_size < 1 or self.max_background_attempts < 1:
            raise ValueError("ROI size and maximum background attempts must be positive")


class TripletDetectionModel(DetectionModel):
    """Stock Detect API; optional Neck DCN, plus a training-only auxiliary loss."""

    def __init__(self, cfg, ch=3, nc=None, verbose=True, triplet_config: TripletConfig | None = None,
                 dcn_config: DCNConfig | None = None):
        if ch != 3:
            raise ValueError("M1/M2/M3 require three-channel input; repeat grayscale channels in the loader")
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        head = self.model[-1]
        if type(head) is not Detect or len(head.f) != 3:
            raise ValueError("Only a stock three-scale Detect head is supported")
        self.dcn_config = dcn_config or DCNConfig()
        attach_dcn(head, self.dcn_config)
        self.triplet_config = triplet_config or TripletConfig()
        self.triplet_step = 0
        self.steps_per_epoch = 1
        self.last_aux = {}
        self._feature_hook = None
        self._feature_hook_state = None
        self.backward_scale = 1.0  # GradScaler scale supplied by the trainer before each forward.

    def _weight(self) -> float:
        warmup_steps = self.triplet_config.warmup_epochs * self.steps_per_epoch
        if not warmup_steps:
            return self.triplet_config.weight
        return self.triplet_config.weight * min(1.0, self.triplet_step / warmup_steps)

    def finish_backward(self) -> None:
        """Remove the one-batch correction hook after the ordinary backward finishes."""
        if self._feature_hook is not None:
            if not self._feature_hook_state["fired"]:
                raise RuntimeError("Feature gradient hook did not run during backward")
            self._feature_hook.remove()
            self._feature_hook = None
            self._feature_hook_state = None

    def loss(self, batch, preds=None):
        if not self.training or preds is not None:
            return super().loss(batch, preds)
        if self._feature_hook is not None:
            raise RuntimeError("Previous feature hook survived a backward pass")
        head = self.model[-1]
        if type(head) is not Detect or len(head.f) != 3:
            raise RuntimeError("Expected standard three-scale Detect")
        captured = []

        def capture(_module, inputs):
            scales = inputs[0]
            if len(scales) != 3:
                raise RuntimeError("Detect did not receive P3/P4/P5")
            captured.append(tuple(scales))

        capture_handle = head.register_forward_pre_hook(capture)
        try:
            detection_loss, loss_items = super().loss(batch)
        finally:
            capture_handle.remove()
        if len(captured) != 1:
            raise RuntimeError("Expected exactly one Detect forward")
        features = captured[0][{"P3": 0, "P4": 1, "P5": 2}[self.triplet_config.feature_scale]]
        if not features.requires_grad:
            raise RuntimeError("Shared Detect input has no gradient path")
        batch_size = batch["img"].shape[0]
        detection_total = detection_loss.sum()  # Ultralytics scales each detection term by batch size.
        config = self.triplet_config
        triplet_loss, count, sample_info = object_triplet_loss(
            features, batch, config.margin, roi_size=getattr(config, 'roi_size', 3),
            aligned=getattr(config, 'aligned', True),
            max_background_attempts=getattr(config, 'max_background_attempts', 81))
        triplet_total = triplet_loss * batch_size  # Match Ultralytics' batch scaling without changing M0.
        weight = self._weight()
        self.triplet_step += 1
        stats = {
            "batch_size": batch_size,
            "triplets": count,
            "triplet_denominator": count,
            "valid_images": sample_info["valid_images"],
            "violating_triplets": sample_info["violating_triplets"],
            "triplet_loss": float(triplet_loss.detach()),
            "detection_loss_returned": float(detection_total.detach()),
            "weighted_triplet_loss_returned": weight * float(triplet_total.detach()),
            "detection_loss_per_image": float(detection_total.detach()) / batch_size,
            "weighted_triplet_loss_per_image": weight * float(triplet_loss.detach()),
            "lambda_eff": weight,
            "det_norm": 0.0,
            "tri_norm_before": 0.0,
            "tri_norm_after": 0.0,
            "weighted_tri_det_norm_ratio": 0.0,
            "dot_before": 0.0,
            "dot_after": 0.0,
            "cos_before": 0.0,
            "cos_after": 0.0,
            "gradient_pair": 0,
            "conflict": 0,
            "projected": 0,
            "nonfinite_gradient_pair": 0,
        }
        if not count or weight == 0:
            self.last_aux = stats
            return detection_total, loss_items

        # Keep normal parameter backward separate: these calls inspect dL/dF only.
        # Probe SAME-scaled losses, then unscale in FP32. lambda_eff and B
        # already enter the auxiliary gradient here; the hook must not repeat them.
        scale = self.backward_scale
        if scale <= 0 or not torch.isfinite(torch.tensor(scale)):
            raise ValueError("GradScaler scale must be finite and positive")
        det_grad = torch.autograd.grad(scale * detection_total, features, retain_graph=True, allow_unused=True)[0]
        tri_grad = torch.autograd.grad(scale * weight * triplet_total, features, retain_graph=True, allow_unused=True)[0]
        if det_grad is not None and tri_grad is not None:
            gd, gt = det_grad.detach().float() / scale, tri_grad.detach().float() / scale
            if not torch.isfinite(gd).all() or not torch.isfinite(gt).all():
                # Normal backward/GradScaler handles overflow; never inject NaN correction.
                stats['nonfinite_gradient_pair'] = 1
                self.last_aux = stats
                return detection_total + weight * triplet_total, loss_items
            det_norm_sq = torch.sum(gd * gd)
            tri_norm_sq = torch.sum(gt * gt)
            stats["det_norm"] = float(det_norm_sq.sqrt())
            stats["tri_norm_before"] = float(tri_norm_sq.sqrt())
            stats["tri_norm_after"] = stats["tri_norm_before"]
            stats["weighted_tri_det_norm_ratio"] = float(
                tri_norm_sq.sqrt() / (det_norm_sq.sqrt() + 1e-12)
            )
            if det_norm_sq > 1e-12 and tri_norm_sq > 1e-12:
                dot = torch.sum(gd * gt)
                denominator = (det_norm_sq * tri_norm_sq).sqrt()
                stats["gradient_pair"] = 1
                stats["dot_before"] = float(dot)
                stats["cos_before"] = float(dot / denominator)
                stats["conflict"] = int(dot < 0)
                projected, conflict = projected_auxiliary_gradient(gd, gt)
                apply_projection = self.triplet_config.projection and weight > 0 and conflict
                if not apply_projection:
                    projected = gt
                projected_norm = torch.linalg.vector_norm(projected)
                stats["tri_norm_after"] = float(projected_norm)
                dot_after = torch.sum(gd * projected)
                stats["dot_after"] = float(dot_after)
                if projected_norm > 1e-12:
                    stats["cos_after"] = float(dot_after / (det_norm_sq.sqrt() * projected_norm))
                if apply_projection:
                    self._feature_hook, self._feature_hook_state = register_projection_correction(
                        features, gt, projected, 1.0, self.backward_scale
                    )
                    stats["projected"] = 1
        self.last_aux = stats
        return detection_total + weight * triplet_total, loss_items
