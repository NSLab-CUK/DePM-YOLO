# ===============================
# File: ultralytics/nn/modules/ae.py
# ===============================
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.losses_ae import (
    hybrid_loss, ssim_loss, structural_loss, perceptual_loss,
    pretrain_loss, pretrain_loss_weighted, pretrain_loss_pt   # ← add
)

# -------------------------
# VGG-style building blocks
# -------------------------
class VGGBlock(nn.Module):
    """
    VGG 스타일: (Conv3x3 → BN → ReLU) × n_convs
    """
    def __init__(self, in_ch, out_ch, n_convs=2, p_drop=0.0):
        super().__init__()
        layers = []
        for i in range(n_convs):
            cin = in_ch if i == 0 else out_ch
            layers += [
                nn.Conv2d(cin, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        if p_drop > 0:
            layers.append(nn.Dropout2d(p_drop))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class UpVGGBlock(nn.Module):
    """
    Upsample(×2) → VGGBlock
    """
    def __init__(self, in_ch, out_ch, n_convs=2, p_drop=0.0, mode="bilinear"):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode=mode, align_corners=False if mode == "bilinear" else None)
        self.conv = VGGBlock(in_ch, out_ch, n_convs=n_convs, p_drop=p_drop)

    def forward(self, x):
        x = self.up(x)
        x = self.conv(x)
        return x


class AutoEncoder(nn.Module):
    """
    Encoder = 4단 (VGGBlock × {2,2,3,3} + MaxPool)
    Bottleneck = VGGBlock × 3 (해상도 H/16 유지)
    Decoder = 5단 (UpVGGBlock ×4 + 최종 1×1 Conv)
    출력: (B,3,H,W) = [i, i_hat_norm, |i-i_hat|_norm]
    """
    def __init__(self, loss_type: str = "hybrid", base_ch: int = 64, p_drop: float = 0.10):
        super().__init__()
        self.loss_type = loss_type.lower()

        ch1 = base_ch          # 64
        ch2 = base_ch * 2      # 128
        ch3 = base_ch * 4      # 256
        ch4 = base_ch * 8      # 512

        # -------- Encoder --------
        self.enc1 = VGGBlock(1,   ch1, n_convs=2, p_drop=0.0)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = VGGBlock(ch1, ch2, n_convs=2, p_drop=0.05)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = VGGBlock(ch2, ch3, n_convs=3, p_drop=0.10)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = VGGBlock(ch3, ch4, n_convs=3, p_drop=0.10)
        self.pool4 = nn.MaxPool2d(2)  # 총 다운샘플 ×16

        # -------- Bottleneck --------
        self.bottleneck = VGGBlock(ch4, ch4, n_convs=3, p_drop=0.15)

        # -------- Decoder --------
        self.up1 = UpVGGBlock(ch4, ch3, n_convs=3, p_drop=0.10)
        self.up2 = UpVGGBlock(ch3, ch2, n_convs=3, p_drop=0.10)
        self.up3 = UpVGGBlock(ch2, ch1, n_convs=2, p_drop=0.05)
        self.up4 = UpVGGBlock(ch1, ch1, n_convs=2, p_drop=0.0)

        self.out_conv = nn.Conv2d(ch1, 1, kernel_size=1)
        self.out_act  = nn.Sigmoid()

    # -----------------------------------
    # Utilities
    # -----------------------------------
    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Tuple/dtype/scale/3ch→1ch 안전 전처리."""
        if isinstance(x, tuple):
            x = x[0]
        if x.dtype != torch.float32:
            x = x.float()
        if torch.is_tensor(x) and x.max() > 1.5:
            x = x / 255.0
        if x.ndim == 4 and x.shape[1] == 3:
            x = x.mean(dim=1, keepdim=True)
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"AutoEncoder expects (B,1,H,W); got {tuple(x.shape)}")
        return x

    @staticmethod
    def minmax_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1)
        min_val = x_flat.min(dim=2, keepdim=True)[0].view(B, C, 1, 1)
        max_val = x_flat.max(dim=2, keepdim=True)[0].view(B, C, 1, 1)
        return (x - min_val) / (max_val - min_val + eps)

    # -----------------------------------
    # Forward
    # -----------------------------------
    def forward(self, x: torch.Tensor, return_loss: bool = False, return_recon: bool = False):
        x_in = x  # keep original input for YOLO front-end
        x = self._preprocess(x)
        i = x  # AE input (B,1,H,W)

        # ----- Encoder -----
        x = self.enc1(i); x = self.pool1(x)
        x = self.enc2(x); x = self.pool2(x)
        x = self.enc3(x); x = self.pool3(x)
        x = self.enc4(x); x = self.pool4(x)

        # ----- Bottleneck -----
        x = self.bottleneck(x)

        # ----- Decoder -----
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        i_hat = self.out_act(self.out_conv(x))  # (B,1,H,W)

        # YOLO 입력은 '원본 3채널' 유지, 1채널이면 3채널로 복제
        if x_in.ndim == 4 and x_in.shape[1] == 3:
            three_channel_output = x_in
        else:
            three_channel_output = i.repeat(1, 3, 1, 1)

        if return_loss:
            if self.loss_type == "l1":
                loss = F.l1_loss(i_hat, i)
            elif self.loss_type == "ssim":
                loss = ssim_loss(i_hat, i)
            elif self.loss_type == "structural":
                loss = structural_loss(i_hat, i)
            elif self.loss_type == "perceptual":
                loss = perceptual_loss(i_hat, i)
            elif self.loss_type == "hybrid":
                loss = hybrid_loss(i_hat, i)
            elif self.loss_type == "pretrain":             # 기존 전역형
                loss = pretrain_loss_pt(i_hat, i)          # ← 래퍼로 (pred,target) 호환
            elif self.loss_type == "pretrain_weight":      # 가중 프리트레인 (비대칭)
                loss = pretrain_loss_weighted(i_hat, i)    # ← 반드시 (pred,target)
            else:
                raise ValueError(f"Invalid loss_type: {self.loss_type}")



            if return_recon:
                return three_channel_output, i_hat, loss
            return three_channel_output, loss

        else:
            if return_recon:
                return three_channel_output, i_hat
            return three_channel_output

    def get_reconstruction(self, x: torch.Tensor) -> torch.Tensor:
        """PSNR 등 계산용으로 순수 재구성(i_hat)만 반환."""
        x = self._preprocess(x)
        x = self.enc1(x); x = self.pool1(x)
        x = self.enc2(x); x = self.pool2(x)
        x = self.enc3(x); x = self.pool3(x)
        x = self.enc4(x); x = self.pool4(x)
        x = self.bottleneck(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        i_hat = self.out_act(self.out_conv(x))
        return i_hat
