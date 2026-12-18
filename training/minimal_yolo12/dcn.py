"""Residual DCNv2 at the final Neck outputs, before stock Detect."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torchvision.ops import deform_conv2d


@dataclass(frozen=True)
class DCNConfig:
    enabled: bool = False
    modulated: bool = True
    groups: int = 1
    deformable_groups: int = 1
    residual_scale: float = 0.1

    def __post_init__(self):
        if self.groups < 1 or self.deformable_groups < 1 or not math.isfinite(self.residual_scale) or self.residual_scale <= 0:
            raise ValueError("Positive DCN groups and finite positive residual scale required")


class DCNRefinement(nn.Module):
    """x + scale * SiLU(BN(DCN(x))); FP32 operation, no convolution fallback."""
    def __init__(self, channels, config):
        super().__init__()
        if channels % config.groups or channels % config.deformable_groups:
            raise ValueError("Channels must divide both group counts")
        self.offset = nn.Conv2d(channels, 18 * config.deformable_groups, 3, padding=1)
        self.mask = nn.Conv2d(channels, 9 * config.deformable_groups, 3, padding=1) if config.modulated else None
        self.weight = nn.Parameter(torch.empty(channels, channels // config.groups, 3, 3))
        self.norm = nn.BatchNorm2d(channels, eps=1e-3, momentum=0.03)
        self.activation = nn.SiLU()
        self.residual_scale = config.residual_scale
        nn.init.zeros_(self.offset.weight); nn.init.zeros_(self.offset.bias)
        if self.mask is not None:
            nn.init.zeros_(self.mask.weight); nn.init.zeros_(self.mask.bias)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.ones_(self.norm.weight); nn.init.zeros_(self.norm.bias)

    def forward(self, feature):
        if self.training and self.weight.dtype != torch.float32:
            raise RuntimeError("DCN training requires FP32 master parameters; use autocast for AMP")
        # Explicit FP32 island: offset, mask, weight and input have identical dtype.
        with torch.autocast(device_type=feature.device.type, enabled=False):
            x = feature.float()
            offset = torch.nn.functional.conv2d(x, self.offset.weight.float(), self.offset.bias.float(), padding=1)
            mask = None
            if self.mask is not None:
                mask = torch.nn.functional.conv2d(x, self.mask.weight.float(), self.mask.bias.float(), padding=1).sigmoid()
            refined = deform_conv2d(x, offset, self.weight.float(), padding=(1, 1), mask=mask)
            # Float buffers/affine parameters also support half-converted inference.
            if self.norm.training:
                self.norm.num_batches_tracked.add_(1)
            refined = torch.nn.functional.batch_norm(refined, self.norm.running_mean.float(),
                self.norm.running_var.float(), self.norm.weight.float(), self.norm.bias.float(),
                self.norm.training, self.norm.momentum, self.norm.eps)
            output = x + self.residual_scale * self.activation(refined)
        # Keep the shared refined feature in FP32 during training. Casting it
        # to FP16 rounds small projection corrections away before they reach
        # the DCN/backbone; the Detect convolutions still use autocast.
        return output if self.training else output.to(feature.dtype)


def refine_detect_inputs(head, inputs):
    """Pickle-safe persistent hook; runs before the temporary Triplet capture."""
    if len(inputs[0]) != 3:
        raise RuntimeError("DCN needs three final Neck features")
    return ([module(x) for module, x in zip(head.dcn_refinement, inputs[0])],)


def attach_dcn(head, config):
    if not config.enabled:
        return
    if hasattr(head, 'dcn_refinement'):
        raise RuntimeError("DCN already attached")
    channels = [branch[0].conv.in_channels for branch in head.cv2]
    head.dcn_refinement = nn.ModuleList([DCNRefinement(c, config) for c in channels])
    head.register_forward_pre_hook(refine_detect_inputs, prepend=True)
