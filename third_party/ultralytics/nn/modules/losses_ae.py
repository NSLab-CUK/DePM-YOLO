# losses_ae.py
import torch
import torch.nn.functional as F
from torchvision import models
import math  # 함수 안에서 사용 가능 (또는 파일 맨 위)

# ─── Global VGG16 Feature Extractor (Perceptual Loss용) ───
try:
    from torchvision.models import VGG16_Weights
    _vgg_weights = VGG16_Weights.DEFAULT
except Exception:
    _vgg_weights = None  # 오프라인/구버전 호환 폴백
vgg = models.vgg16(weights=_vgg_weights).features[:16]
vgg.eval()
for p in vgg.parameters():
    p.requires_grad = False

# ─── Structural Loss (L1) ───
def structural_loss(x_hat, x):
    return F.l1_loss(x_hat, x)

# ─── SSIM Loss ───
def ssim_loss(x, y, window_size=11):

    def gaussian(size, sigma):
        gauss = torch.tensor([math.exp(-(x - size // 2)**2 / (2 * sigma**2)) for x in range(size)])
        return gauss / gauss.sum()

    def create_window(size, channel):
        _1d = gaussian(size, 1.5).unsqueeze(1)
        _2d = _1d @ _1d.T
        window = _2d.expand(channel, 1, size, size).contiguous()
        return window


    channel = x.shape[1]
    window = create_window(window_size, channel).to(device=x.device, dtype=x.dtype)

    mu_x = F.conv2d(x, window, padding=window_size // 2, groups=channel)
    mu_y = F.conv2d(y, window, padding=window_size // 2, groups=channel)

    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, window, padding=window_size // 2, groups=channel) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=window_size // 2, groups=channel) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=window_size // 2, groups=channel) - mu_xy

    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_n = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    ssim_d = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    ssim = ssim_n / ssim_d
    return 1 - ssim.mean()

# ─── Perceptual Loss ───
def perceptual_loss(x_hat, x):
    x_hat_up = F.interpolate(x_hat.repeat(1, 3, 1, 1), size=(224, 224), mode='bilinear', align_corners=False)
    x_up = F.interpolate(x.repeat(1, 3, 1, 1), size=(224, 224), mode='bilinear', align_corners=False)

    # ⭐ ImageNet 정규화(0-1 스케일 가정)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    x_hat_up = (x_hat_up - mean) / std
    x_up = (x_up - mean) / std

    # ⭐ VGG를 입력과 같은 디바이스로 이동
    vgg_device = x.device
    vgg.to(vgg_device)

    # AMP/half-precision에서 VGG는 FP32로 안전하게 계산
    x_hat_up = x_hat_up.to(vgg_device, dtype=torch.float32)
    x_up = x_up.to(vgg_device, dtype=torch.float32)
    with torch.cuda.amp.autocast(enabled=False):
        return F.l1_loss(vgg(x_hat_up), vgg(x_up))

# ─── Hybrid Loss ───
def hybrid_loss(x_hat, x, alpha=0.5, beta=0.3, gamma=0.2):
    return (
        alpha * structural_loss(x_hat, x) +
        beta * ssim_loss(x_hat, x) +
        gamma * perceptual_loss(x_hat, x)
    )

# ─── pretrain_loss(전역형) 추가: L1 + (1−SSIM) + Gradient + TV(diff) ───
def _tv_loss(x):
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    return dx.abs().mean() + dy.abs().mean()

def _sobel_grad(img):
    import torch
    kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], device=img.device, dtype=img.dtype).view(1,1,3,3)
    ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], device=img.device, dtype=img.dtype).view(1,1,3,3)
    gx = F.conv2d(img, kx, padding=1); gy = F.conv2d(img, ky, padding=1)
    return gx, gy

def _ssim_local_loss(x, y, window=7):
    pad = window // 2
    mu_x = F.avg_pool2d(x, window, 1, pad); mu_y = F.avg_pool2d(y, window, 1, pad)
    sigma_x = F.avg_pool2d(x*x, window, 1, pad) - mu_x**2
    sigma_y = F.avg_pool2d(y*y, window, 1, pad) - mu_y**2
    sigma_xy = F.avg_pool2d(x*y, window, 1, pad) - mu_x*mu_y
    C1, C2 = 0.01**2, 0.03**2
    ssim = ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2))/((mu_x**2+mu_y**2 + C1)*(sigma_x + sigma_y + C2))
    return ((1 - ssim) / 2).clamp(0, 1).mean()

def pretrain_loss(x, x_hat, alpha=0.5, beta=0.3, gamma=0.2, lambda_tv=1e-4):  #삭제
    l1 = (x - x_hat).abs().mean()
    l_ssim = _ssim_local_loss(x, x_hat, window=7)
    gx, gy = _sobel_grad(x); ghx, ghy = _sobel_grad(x_hat)
    l_grad = (gx - ghx).abs().mean() + (gy - ghy).abs().mean()
    l_tv = _tv_loss((x - x_hat).abs())
    return alpha*l1 + beta*l_ssim + gamma*l_grad + lambda_tv*l_tv


# ─────────────────────────────────────────────────────────
# (필요 시) 보조 함수 존재 확인. 없으면 간단 fallback 제공.
# ─────────────────────────────────────────────────────────
def _maybe_has(name: str):
    return name in globals() and callable(globals()[name])

if not _maybe_has("_sobel_grad"):
    def _sobel_grad(img):
        kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], device=img.device, dtype=img.dtype).view(1,1,3,3)
        ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], device=img.device, dtype=img.dtype).view(1,1,3,3)
        gx = F.conv2d(img, kx, padding=1)
        gy = F.conv2d(img, ky, padding=1)
        return gx, gy

if not _maybe_has("_tv_loss"):
    def _tv_loss(x):
        dx = x[..., :, 1:] - x[..., :, :-1]
        dy = x[..., 1:, :] - x[..., :-1, :]
        return dx.abs().mean() + dy.abs().mean()

# ─────────────────────────────────────────────────────────
# 작은 디버그 유틸
# ─────────────────────────────────────────────────────────
@torch.no_grad()
def _stat(t: torch.Tensor):
    if t is None or t.numel() == 0:
        return {"shape": tuple(t.shape) if t is not None else None, "numel": 0}
    return {
        "shape": tuple(t.shape),
        "numel": t.numel(),
        "min": float(torch.nan_to_num(t).min().item()),
        "max": float(torch.nan_to_num(t).max().item()),
        "mean": float(torch.nan_to_num(t).mean().item()),
        "nan": int(torch.isnan(t).any().item()),
        "inf": int(torch.isinf(t).any().item()),
        "finite": int(torch.isfinite(t).all().item()),
    }

def _emit(debug, prefix, payload: dict, debug_cb=None):
    if not debug:
        return
    # 콘솔 출력
    print(f"[ROI-LOSS DEBUG]{' ' + prefix if prefix else ''} :: {payload}")
    # 외부 로거 콜백 (예: wandb.log)
    if callable(debug_cb):
        try:
            # 평탄화해서 숫자만 보내기
            flat = {}
            for k, v in payload.items():
                if isinstance(v, (int, float)):
                    flat[k] = v
                elif isinstance(v, dict):
                    for kk, vv in v.items():
                        if isinstance(vv, (int, float)):
                            flat[f"{k}/{kk}"] = vv
            if flat:
                debug_cb(flat)
        except Exception:
            pass

# ─────────────────────────────────────────────────────────
# GT → Mask
# ─────────────────────────────────────────────────────────
def yolo_targets_to_mask(targets, imgsz, *, debug: bool=False, debug_prefix: str="", debug_cb=None):
    """
    targets: (N,6) [b, cls, xc, yc, w, h] (0~1 정규화)
    imgsz  : (H, W)
    """
    H, W = imgsz
    if targets is None or targets.numel() == 0:
        # 빈 배치 대응
        B = 0
        device = targets.device if (targets is not None and hasattr(targets, "device")) else torch.device("cpu")
        mask = torch.zeros(0, 1, H, W, device=device)
        _emit(debug, debug_prefix, {"msg": "empty targets", "H": H, "W": W}, debug_cb)
        return mask

    B = int(targets[:, 0].max().item()) + 1
    device = targets.device
    mask = torch.zeros(B, 1, H, W, device=device)

    # 좌표 이상치 클램프(정규화 범위 벗어난 값 방어)
    targets = targets.clone()
    targets[:, 2:6] = targets[:, 2:6].clamp_(0.0, 1.0)

    for t in targets:
        b, cls, xc, yc, w, h = t
        b = int(b.item())
        if b < 0 or b >= B:
            _emit(debug, debug_prefix, {"warn": "batch index out of range", "b": b, "B": B}, debug_cb)
            continue
        x1 = int((xc - w/2) * W); y1 = int((yc - h/2) * H)
        x2 = int((xc + w/2) * W); y2 = int((yc + h/2) * H)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 > x1 and y2 > y1:
            mask[b, 0, y1:y2, x1:x2] = 1.0
        else:
            _emit(debug, debug_prefix, {"warn": "degenerate box", "x1": x1, "y1": y1, "x2": x2, "y2": y2}, debug_cb)

    # 커버리지 통계
    with torch.no_grad():
        area = mask.sum(dim=(-1, -2, -3))  # per-batch pixel count
        coverage = (area / float(H * W)).tolist() if B > 0 else []
        payload = {
            "mask_stats": _stat(mask),
            "coverage_mean": float(sum(coverage)/max(1, len(coverage))) if coverage else 0.0,
            "coverage_min": float(min(coverage)) if coverage else 0.0,
            "coverage_max": float(max(coverage)) if coverage else 0.0,
        }
        _emit(debug, debug_prefix, payload, debug_cb)

    return mask

# ─────────────────────────────────────────────────────────
# ROI 가중 하이브리드 로스
# ─────────────────────────────────────────────────────────
def roi_hybrid_loss(
    x, x_hat, mask=None,
    alpha: float=0.3, beta: float=0.8, gamma: float=0.25, lambda_tv: float=2e-4,
    *, roi_dilate: int = 0,
    debug: bool=False, debug_prefix: str="", debug_cb=None
):
    """
    x, x_hat: (B,1,H,W) in [0,1]
    mask    : (B,1,H,W) in {0,1} or [0,1]
    """
    # ── 안전 검사 ───────────────────────────────────────────
    if x.dtype != x_hat.dtype:
        _emit(debug, debug_prefix, {"warn": "dtype mismatch", "x_dtype": str(x.dtype), "x_hat_dtype": str(x_hat.dtype)}, debug_cb)
    if x.shape != x_hat.shape:
        raise ValueError(f"[roi_hybrid_loss] shape mismatch: x{tuple(x.shape)} vs x_hat{tuple(x_hat.shape)}")
    if x.dim() != 4 or x.shape[1] != 1:
        raise ValueError(f"[roi_hybrid_loss] x must be (B,1,H,W), got {tuple(x.shape)}")
    if mask is not None and (mask.shape != x.shape):
        raise ValueError(f"[roi_hybrid_loss] mask shape {tuple(mask.shape)} must match x {tuple(x.shape)}")

    # 범위 경고 (학습 초기 방어용)
    with torch.no_grad():
        xs = _stat(x); xhs = _stat(x_hat)
        _emit(debug, debug_prefix, {"x": xs, "x_hat": xhs}, debug_cb)
        if xs["max"] > 1.01 or xs["min"] < -0.01:
            _emit(debug, debug_prefix, {"warn": "x out of [0,1]?" , "x_min": xs["min"], "x_max": xs["max"]}, debug_cb)
        if xhs["max"] > 1.01 or xhs["min"] < -0.01:
            _emit(debug, debug_prefix, {"warn": "x_hat out of [0,1]?" , "xhat_min": xhs["min"], "xhat_max": xhs["max"]}, debug_cb)

    # ── 본 계산 ────────────────────────────────────────────
    diff = (x - x_hat).abs()

    # 1) 전역 L1
    l1_all = diff.mean()

    # 2) ROI L1 (없으면 전역과 동일)
    if mask is None:
        l1_mask = l1_all
        m_stat = None
    else:
        # 선택적 팽창으로 작은 ROI 보정(Recall 개선 목적)
        m = mask
        if roi_dilate and roi_dilate > 0:
            k_d = 2 * roi_dilate + 1
            ker_d = torch.ones(1, 1, k_d, k_d, device=m.device, dtype=m.dtype)
            m = torch.clamp((F.conv2d(m, ker_d, padding=roi_dilate) > 0).float(), 0, 1)
        # 경계 부드럽게(박스 평균; 간단/빠름)
        k = 11; pad = k // 2
        ker = torch.ones(1, 1, k, k, device=m.device, dtype=m.dtype) / (k * k)
        m = torch.clamp(F.conv2d(m, ker, padding=pad), 0, 1)
        denom = (m.sum() + 1e-6)
        l1_mask = (diff * m).sum() / denom
        if debug:
            with torch.no_grad():
                m_stat = _stat(m)
                m_cov = float(m.mean().item())
                _emit(debug, debug_prefix, {"mask/after_blur_mean": m_cov, "mask_stats": m_stat}, debug_cb)

    # 3) Gradient consistency
    gx, gy = _sobel_grad(x)
    ghx, ghy = _sobel_grad(x_hat)
    l_grad = (gx - ghx).abs().mean() + (gy - ghy).abs().mean()

    # 4) TV on difference
    l_tv = _tv_loss(diff)

    # 합산
    loss = alpha * l1_all + beta * l1_mask + gamma * l_grad + lambda_tv * l_tv

    # NaN/Inf 방어
    if torch.isnan(loss) or torch.isinf(loss):
        _emit(True, debug_prefix, {
            "error": "loss is NaN/Inf",
            "l1_all": float(l1_all.detach().item()),
            "l1_mask": float(l1_mask.detach().item()),
            "l_grad": float(l_grad.detach().item()),
            "l_tv": float(l_tv.detach().item()),
        }, debug_cb)
        # 안전하게 대체(학습 불가 상황 회피)
        loss = torch.nan_to_num(loss, nan=0.0, posinf=1e4, neginf=-1e4)

    # 디버그 수치 리포트
    _emit(debug, debug_prefix, {
        "l1_all": float(l1_all.detach().item()),
        "l1_mask": float(l1_mask.detach().item()),
        "l_grad": float(l_grad.detach().item()),
        "l_tv": float(l_tv.detach().item()),
        "loss": float(loss.detach().item()),
        "alpha": alpha, "beta": beta, "gamma": gamma, "lambda_tv": lambda_tv
    }, debug_cb)

    return loss

# ──────────────────────────────────────────────────────────────────────────────
# (A) 시그니처 호환용 래퍼: 기존 pretrain_loss(x, x_hat)을 (pred, target)로 호출하기 위함
# ──────────────────────────────────────────────────────────────────────────────
def pretrain_loss_pt(pred, target, **kw):
    # 기존 pretrain_loss는 (x, x_hat) 순서이므로 뒤집어 호출
    return pretrain_loss(target, pred, **kw)

# ──────────────────────────────────────────────────────────────────────────────
# (B) 프리트레인 가중 손실: (pred, target) 받음. W는 'target'에서 계산!
# ──────────────────────────────────────────────────────────────────────────────
def _vertical_decay_mask(H, W, start=0.72, steep=12.0, device="cpu"):
    y = torch.linspace(0, 1, steps=H, device=device).view(H, 1)
    ramp = torch.sigmoid(steep * (y - start))  # 위~0, 아래~1
    depth = 1.0 - ramp                          # 위~1, 아래~0
    return depth.expand(H, W)

def _pad_mask_zero(x, k: int = 11, tol_var: float = 1e-6, tol_val: float = 1e-3):
    """
    상수(=패딩) 영역 마스크. C=1에서도 안전.
    - k: 국소 윈도우 크기(홀수 권장)
    - tol_var: 국소분산 임계
    - tol_val: 패딩값(≈0)에 대한 절대값 임계
    return: (B,1,H,W), 1=패딩으로 간주
    """
    # 국소 평균/분산(채널별로 계산되지만 C=1 가정하에 동작)
    mu  = F.avg_pool2d(x, k, stride=1, padding=k//2)
    mu2 = F.avg_pool2d(x * x, k, stride=1, padding=k//2)
    var = (mu2 - mu * mu).clamp_min(0)

    # 거의 상수 + 값도 거의 0인 곳만 패딩으로
    const = (var < tol_var)
    near0 = (mu.abs() < tol_val)
    return (const & near0).float()

def _edge_map(x):
    gx, gy = _sobel_grad(x)                         # (B,1,H,W)
    G = (gx.pow(2) + gy.pow(2)).sqrt()
    G = (G - G.amin(dim=(2,3), keepdim=True)) / (G.amax(dim=(2,3), keepdim=True) - G.amin(dim=(2,3), keepdim=True) + 1e-6)
    return G.clamp(0, 1)

def _ssim_local_loss_weighted(x, y, window=7, weight=None, eps=1e-6):
    pad = window // 2
    mu_x = F.avg_pool2d(x, window, 1, pad); mu_y = F.avg_pool2d(y, window, 1, pad)
    sigma_x = F.avg_pool2d(x*x, window, 1, pad) - mu_x**2
    sigma_y = F.avg_pool2d(y*y, window, 1, pad) - mu_y**2
    sigma_xy = F.avg_pool2d(x*y, window, 1, pad) - mu_x*mu_y
    C1, C2 = 0.01**2, 0.03**2
    ssim = ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2))/((mu_x**2+mu_y**2 + C1)*(sigma_x + sigma_y + C2))
    loss_map = ((1 - ssim) / 2).clamp(0, 1)  # (B,1,H,W)
    if weight is None:
        return loss_map.mean()
    if weight.dim() == 2:
        weight = weight.unsqueeze(0).unsqueeze(0)
    w = weight / (weight.mean() + eps)
    return (loss_map * w).mean()

def _make_pretrain_weight(target, depth_start=0.72, depth_steep=12.0, bg_w=0.30, k_edge=0.50):
    B, C, H, W = target.shape
    dev = target.device
    depth = _vertical_decay_mask(H, W, start=depth_start, steep=depth_steep, device=dev)  # (H,W)
    base  = bg_w + (1.0 - bg_w) * depth                 # bottom≈bg_w
    base  = base.unsqueeze(0).unsqueeze(0)              # (1,1,H,W)
    E     = _edge_map(target)                           # (B,1,H,W)
    P     = _pad_mask_zero(target)                      # (B,1,H,W) 1=패딩
    W     = (base + k_edge * E) * (1.0 - P)             # (B,1,H,W)
    W     = W / (W.mean() + 1e-6)                       # 평균 1로 정규화
    return W.clamp(min=0.0)

def pretrain_loss_weighted(pred, target,
                           alpha=0.5, beta=0.3, gamma=0.2, lambda_tv=1e-4,
                           depth_start=0.72, depth_steep=12.0, bg_w=0.30, k_edge=0.50,
                           lambda_low=0.0):
    # ※ 핵심: W는 반드시 'target'으로부터 산출
    W = _make_pretrain_weight(target, depth_start, depth_steep, bg_w, k_edge)  # (B,1,H,W)

    diff   = (target - pred).abs()
    L1     = (diff * W).mean()

    gx, gy   = _sobel_grad(target); ghx, ghy = _sobel_grad(pred)
    L_grad   = (((gx - ghx).abs() + (gy - ghy).abs()) * W).mean()

    L_ssim   = _ssim_local_loss_weighted(target, pred, window=7, weight=W)

    if lambda_low > 0:
        d_blur = F.avg_pool2d(diff, kernel_size=21, stride=1, padding=10)
        L_low  = (d_blur * W).mean()
    else:
        L_low  = 0.0

    L_tv   = _tv_loss(diff)
    return alpha*L1 + beta*L_ssim + gamma*L_grad + lambda_tv*L_tv + lambda_low*L_low
