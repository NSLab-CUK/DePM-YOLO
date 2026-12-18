import math
import os
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml

from ultralytics.utils.ops import clip_boxes


def _to_serializable(value: Any) -> Any:
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


@dataclass
class EdgeRefineConfig:
    """Configuration container for edge-driven box refinement."""

    enabled: bool = False
    channel: str = "recon"
    blur_ksize: int = 5
    canny_low: float = 50.0
    canny_high: float = 150.0
    topk_contours: int = 3
    min_area_ratio: float = 0.01
    wh_max_ratio: float = 25.0
    lambda_pos: float = 1.0
    lambda_size: float = 1.0
    expand_ratio: float = 0.15
    debug: bool = False
    debug_max_samples: int = 12
    debug_dir: str = "edge_refine_debug"
    stats_hist_limit: int = 4096

    def merge(self, other: Dict[str, Any]) -> None:
        if not isinstance(other, dict):
            return
        for key, val in other.items():
            if not hasattr(self, key):
                continue
            setattr(self, key, val)
        self._clamp()

    def copy(self) -> "EdgeRefineConfig":
        return EdgeRefineConfig(**self.to_dict())

    def _clamp(self) -> None:
        self.blur_ksize = max(1, int(self.blur_ksize))
        if self.blur_ksize % 2 == 0:
            self.blur_ksize += 1
        self.canny_low = float(max(0.0, self.canny_low))
        self.canny_high = float(max(self.canny_low + 1.0, self.canny_high))
        self.topk_contours = max(1, int(self.topk_contours))
        self.min_area_ratio = max(0.0, float(self.min_area_ratio))
        self.wh_max_ratio = max(1.0, float(self.wh_max_ratio))
        self.lambda_pos = float(self.lambda_pos)
        self.lambda_size = float(self.lambda_size)
        self.expand_ratio = max(0.0, float(self.expand_ratio))
        self.debug_max_samples = max(0, int(self.debug_max_samples))
        self.stats_hist_limit = max(32, int(self.stats_hist_limit))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "channel": self.channel,
            "blur_ksize": int(self.blur_ksize),
            "canny_low": float(self.canny_low),
            "canny_high": float(self.canny_high),
            "topk_contours": int(self.topk_contours),
            "min_area_ratio": float(self.min_area_ratio),
            "wh_max_ratio": float(self.wh_max_ratio),
            "lambda_pos": float(self.lambda_pos),
            "lambda_size": float(self.lambda_size),
            "expand_ratio": float(self.expand_ratio),
            "debug": bool(self.debug),
            "debug_max_samples": int(self.debug_max_samples),
            "debug_dir": self.debug_dir,
            "stats_hist_limit": int(self.stats_hist_limit),
        }


def _yaml_dict(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    try:
        p = Path(path)
        if not p.exists():
            return {}
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_edge_refine_config(
    *,
    args: Optional[Any] = None,
    data_cfg: Optional[Dict[str, Any]] = None,
    yaml_path: Optional[str] = None,
) -> EdgeRefineConfig:
    cfg = EdgeRefineConfig()
    merged: List[Dict[str, Any]] = []
    yaml_path = yaml_path or os.getenv("EDGE_REFINE_CFG", "cfg_edge_refine.yaml")
    merged.append(_yaml_dict(yaml_path).get("edge_refine", _yaml_dict(yaml_path).get("edge-refine", {})))
    if isinstance(data_cfg, dict):
        merged.append(data_cfg.get("edge_refine") or data_cfg.get("edge-refine") or {})
    if args is not None:
        edge_dict = getattr(args, "edge_refine", None)
        if edge_dict is None and hasattr(args, "__dict__"):
            # flattened style e.g. edge_refine_enabled
            edge_dict = {
                k.replace("edge_refine_", ""): v
                for k, v in vars(args).items()
                if k.startswith("edge_refine_")
            }
        merged.append(edge_dict or {})
    env_enabled = os.getenv("EDGE_REFINE_ENABLED")
    if env_enabled is not None:
        merged.append({"enabled": env_enabled.lower() in {"1", "true", "yes"}})
    for source in merged:
        cfg.merge(source or {})
    cfg._clamp()
    return cfg


def _tensor_to_numpy(image: torch.Tensor) -> np.ndarray:
    arr = image.detach().cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    return arr


def _as_uint8_gray(image: np.ndarray) -> np.ndarray:
    arr = image.copy()
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim == 3 and arr.shape[2] >= 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.shape[2] == 3 else cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
    arr = arr.astype(np.float32)
    min_v, max_v = float(arr.min()), float(arr.max())
    if max_v - min_v < 1e-6:
        return np.zeros_like(arr, dtype=np.uint8)
    arr = (arr - min_v) / (max_v - min_v)
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


class EdgeRefineStatsCollector:
    def __init__(self, limit: int = 4096) -> None:
        self.total = 0
        self.applied = 0
        self.status_counts: Dict[str, int] = defaultdict(int)
        self.area_ratios = deque(maxlen=limit)
        self.shape_scores = deque(maxlen=limit)
        self.wh_ratios = deque(maxlen=limit)
        self.center_shifts = deque(maxlen=limit)
        self.size_changes = deque(maxlen=limit)

    def record(self, info: Dict[str, Any]) -> None:
        status = info.get("status", "unknown")
        self.status_counts[status] += 1
        self.total += 1
        if status == "ok":
            self.applied += 1
            if "area_ratio" in info:
                self.area_ratios.append(float(info.get("area_ratio", 0.0)))
            if "shape_score" in info:
                self.shape_scores.append(float(info.get("shape_score", 0.0)))
            if info.get("obb_w") and info.get("obb_h"):
                wr = float(info["obb_w"]) / max(float(info["obb_h"]), 1e-6)
                self.wh_ratios.append(wr)
            if "center_delta" in info:
                self.center_shifts.append(float(info["center_delta"]))
            if "size_delta" in info:
                self.size_changes.append(float(info["size_delta"]))

    def _stats(self, values: Iterable[float]) -> Dict[str, float]:
        vals = list(values)
        if not vals:
            return {"min": 0.0, "max": 0.0, "mean": 0.0}
        return {
            "min": float(min(vals)),
            "max": float(max(vals)),
            "mean": float(sum(vals) / len(vals)),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "applied": self.applied,
            "status_counts": dict(self.status_counts),
            "area_ratio_stats": self._stats(self.area_ratios),
            "shape_score_stats": self._stats(self.shape_scores),
            "wh_ratio_stats": self._stats(self.wh_ratios),
            "center_shift_stats": self._stats(self.center_shifts),
            "size_change_stats": self._stats(self.size_changes),
        }


class EdgeRefineDebugCollector:
    def __init__(self, cfg: EdgeRefineConfig) -> None:
        self.cfg = cfg
        self.samples: List[Dict[str, Any]] = []

    def want_capture(self, status: Optional[str] = None) -> bool:
        if not self.cfg.debug:
            return False
        return len(self.samples) < self.cfg.debug_max_samples

    def add_sample(
        self,
        image: np.ndarray,
        raw_box: np.ndarray,
        refined_box: np.ndarray,
        info: Dict[str, Any],
        contour: Optional[np.ndarray] = None,
        obb_points: Optional[np.ndarray] = None,
    ) -> None:
        if not self.want_capture(info.get("status")):
            return
        img_gray = _as_uint8_gray(image)
        self.samples.append(
            {
                "image": img_gray,
                "raw_box": np.asarray(raw_box, dtype=np.float32),
                "refined_box": np.asarray(refined_box, dtype=np.float32),
                "info": {k: _to_serializable(v) for k, v in info.items()},
                "contour": contour.copy() if contour is not None else None,
                "obb_points": obb_points.copy() if obb_points is not None else None,
            }
        )

    def save(self, save_dir: Path) -> List[Path]:
        if not self.cfg.debug or not self.samples:
            return []
        out_dir = save_dir / self.cfg.debug_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        written: List[Path] = []
        for idx, sample in enumerate(self.samples):
            canvas = sample["image"]
            if canvas.ndim == 2:
                canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
            else:
                canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
            raw_box = sample["raw_box"].astype(int)
            ref_box = sample["refined_box"].astype(int)
            cv2.rectangle(canvas, (raw_box[0], raw_box[1]), (raw_box[2], raw_box[3]), (0, 255, 255), 2)
            cv2.rectangle(canvas, (ref_box[0], ref_box[1]), (ref_box[2], ref_box[3]), (0, 200, 0), 2)
            info = sample["info"]
            if sample.get("contour") is not None:
                cv2.drawContours(canvas, [sample["contour"].astype(np.int32)], -1, (255, 0, 255), 1)
            if sample.get("obb_points") is not None:
                pts = sample["obb_points"].astype(np.int32)
                cv2.polylines(canvas, [pts], isClosed=True, color=(0, 128, 255), thickness=2)
            text = f"{info.get('status','-')} area={info.get('area_ratio','-'):.3f}"
            cv2.putText(canvas, text, (max(0, raw_box[0] - 5), max(15, raw_box[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            fname = out_dir / f"edge_refine_{idx:03d}_{info.get('status','x')}.png"
            cv2.imwrite(str(fname), canvas)
            written.append(fname)
        return written


def _resolved_edge_source(
    sources: Optional[Dict[str, torch.Tensor]],
    channel: str,
) -> Optional[torch.Tensor]:
    if sources is None:
        return None
    if channel in sources and sources[channel] is not None:
        return sources[channel]
    for fallback in ("recon", "input", "diff"):
        if sources.get(fallback) is not None:
            return sources[fallback]
    return None


def refine_box_with_edges(
    img_edge_source: np.ndarray,
    yolo_box_xyxy: np.ndarray,
    cfg: EdgeRefineConfig,
    *,
    debug_collector: Optional[EdgeRefineDebugCollector] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    info: Dict[str, Any] = {"status": "skipped"}
    if not cfg.enabled:
        info["status"] = "disabled"
        return np.asarray(yolo_box_xyxy, dtype=np.float32), info

    image = _as_uint8_gray(img_edge_source)
    H, W = image.shape[:2]
    box = np.asarray(yolo_box_xyxy, dtype=np.float32)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, W - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, H - 1)
    x1, y1, x2, y2 = box.tolist()
    if x2 - x1 < 2 or y2 - y1 < 2:
        info["status"] = "tiny_box"
        return box, info

    w = x2 - x1
    h = y2 - y1
    expand = cfg.expand_ratio
    x1e = max(0.0, x1 - expand * w)
    y1e = max(0.0, y1 - expand * h)
    x2e = min(float(W - 1), x2 + expand * w)
    y2e = min(float(H - 1), y2 + expand * h)
    if x2e - x1e < 2 or y2e - y1e < 2:
        info["status"] = "tiny_roi"
        return box, info

    x1i, y1i = int(np.floor(x1e)), int(np.floor(y1e))
    x2i, y2i = int(np.ceil(x2e)), int(np.ceil(y2e))
    roi = image[y1i:y2i, x1i:x2i]
    if roi.size == 0:
        info["status"] = "empty_roi"
        return box, info

    ksize = max(1, int(cfg.blur_ksize))
    if ksize % 2 == 0:
        ksize += 1
    ksize = min(ksize, max(1, roi.shape[0] // 2 * 2 + 1))
    ksize = min(ksize, max(1, roi.shape[1] // 2 * 2 + 1))
    blurred = cv2.GaussianBlur(roi, (ksize, ksize), 0)
    edges = cv2.Canny(blurred, cfg.canny_low, cfg.canny_high)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        info["status"] = "no_contour"
        return box, info

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[: cfg.topk_contours]
    roi_area = float(max(1.0, roi.shape[0] * roi.shape[1]))
    best_cnt, best_area, best_score = None, 0.0, -1.0
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area <= 0:
            continue
        area_ratio = area / roi_area
        if area_ratio < cfg.min_area_ratio:
            continue
        perimeter = float(cv2.arcLength(cnt, True)) + 1e-6
        shape_score = perimeter / (area + 1e-6)
        if shape_score > best_score:
            best_cnt, best_area, best_score = cnt, area, shape_score

    if best_cnt is None:
        info["status"] = "edge_missing"
        return box, info

    rect = cv2.minAreaRect(best_cnt)
    (cx_r, cy_r), (w_r, h_r), angle_r = rect
    if w_r < h_r:
        w_r, h_r = h_r, w_r
        angle_r += 90.0
    while angle_r < -90.0:
        angle_r += 180.0
    while angle_r > 0.0:
        angle_r -= 180.0
    if h_r < 1e-3 or (w_r / max(h_r, 1e-3)) > cfg.wh_max_ratio:
        info["status"] = "thin_contour"
        return box, info

    cx_img = x1i + cx_r
    cy_img = y1i + cy_r
    pts = cv2.boxPoints(((cx_r, cy_r), (w_r, h_r), angle_r))
    pts_abs = pts.copy()
    pts_abs[:, 0] += x1i
    pts_abs[:, 1] += y1i
    xs = pts_abs[:, 0]
    ys = pts_abs[:, 1]
    x1p, y1p, x2p, y2p = xs.min(), ys.min(), xs.max(), ys.max()
    x1p, y1p = max(0.0, x1p), max(0.0, y1p)
    x2p, y2p = min(float(W - 1), x2p), min(float(H - 1), y2p)

    cx0 = 0.5 * (x1 + x2)
    cy0 = 0.5 * (y1 + y2)
    w0 = x2 - x1
    h0 = y2 - y1
    cx1 = 0.5 * (x1p + x2p)
    cy1 = 0.5 * (y1p + y2p)
    w1 = x2p - x1p
    h1 = y2p - y1p

    lam_pos = float(cfg.lambda_pos)
    lam_size = float(cfg.lambda_size)
    cx = (1.0 - lam_pos) * cx0 + lam_pos * cx1
    cy = (1.0 - lam_pos) * cy0 + lam_pos * cy1
    w_new = (1.0 - lam_size) * w0 + lam_size * w1
    h_new = (1.0 - lam_size) * h0 + lam_size * h1
    refined = np.array(
        [
            max(0.0, cx - w_new / 2.0),
            max(0.0, cy - h_new / 2.0),
            min(float(W - 1), cx + w_new / 2.0),
            min(float(H - 1), cy + h_new / 2.0),
        ],
        dtype=np.float32,
    )

    center_delta = math.hypot(cx - cx0, cy - cy0)
    size_delta = 0.5 * (abs(w_new - w0) + abs(h_new - h0))
    info.update(
        {
            "status": "ok",
            "roi_bounds": (float(x1i), float(y1i), float(x2i), float(y2i)),
            "roi_area": float(roi_area),
            "contour_area": float(best_area),
            "area_ratio": float(best_area / roi_area),
            "shape_score": float(best_score),
            "obb_cx": float(cx_img),
            "obb_cy": float(cy_img),
            "obb_w": float(w_r),
            "obb_h": float(h_r),
            "obb_angle": float(angle_r),
            "center_delta": center_delta,
            "size_delta": size_delta,
        }
    )

    if debug_collector and debug_collector.want_capture(info["status"]):
        debug_collector.add_sample(
            image=image,
            raw_box=box,
            refined_box=refined,
            info=info,
            contour=best_cnt,
            obb_points=pts_abs,
        )

    return refined, info


def maybe_refine_boxes_with_edges(
    preds: List[Dict[str, torch.Tensor]],
    edge_sources: Optional[Dict[str, torch.Tensor]],
    cfg: EdgeRefineConfig,
    *,
    stats: Optional[EdgeRefineStatsCollector] = None,
    debug_collector: Optional[EdgeRefineDebugCollector] = None,
) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    if not cfg.enabled or not preds:
        return preds, preds
    tensor = _resolved_edge_source(edge_sources, cfg.channel)
    if tensor is None:
        return preds, preds

    preds_raw = []
    preds_refined = []
    for idx, pred in enumerate(preds):
        raw_copy = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in pred.items()}
        preds_raw.append(raw_copy)
        refined = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in pred.items()}
        preds_refined.append(refined)
        if "bboxes" not in refined or refined["bboxes"] is None or refined["bboxes"].numel() == 0:
            continue
        if idx >= tensor.shape[0]:
            continue
        edge_img = _tensor_to_numpy(tensor[idx])
        boxes = refined["bboxes"]
        for bi in range(boxes.shape[0]):
            refined_box, info = refine_box_with_edges(
                edge_img,
                boxes[bi].detach().cpu().numpy(),
                cfg,
                debug_collector=debug_collector,
            )
            if stats is not None:
                stats.record(info)
            if info.get("status") == "ok":
                boxes[bi] = torch.as_tensor(refined_box, device=boxes.device, dtype=boxes.dtype)

        refined["bboxes"] = clip_boxes(boxes, (tensor.shape[-2], tensor.shape[-1]))

    return preds_raw, preds_refined
