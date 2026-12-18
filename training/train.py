"""Train, validate, or run inference with the DePM-YOLO research pipeline.

Training uses one CUDA device. Validation and prediction also accept CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "paper.yaml"

# The bundled trainer contains the valid-image mask tracking used by the sampler.
# Use it even when a different Ultralytics release is installed in the environment.
sys.path.insert(0, str(ROOT / "third_party"))

import torch
import yaml

from ultralytics import YOLO
from ultralytics.nn.modules import Detect

from minimal_yolo12.model import TripletConfig
from minimal_yolo12.multiscale import MultiScaleTripletConfig
from minimal_yolo12.trainer import TripletTrainer
from minimal_yolo12.dcn import DCNConfig
from minimal_yolo12.evaluation import EvaluationValidator


def _load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("model", "data"):
        value = Path(config[key])
        if not value.is_absolute() and (ROOT / value).exists():
            config[key] = str((ROOT / value).resolve())
    return config


def _summary(model: YOLO, metrics, mode: str, split: str, data_yaml: str, checkpoint: Path) -> dict:
    box = metrics.box
    indices = list(getattr(box, "ap_class_index", []))
    ap50 = list(getattr(box, "ap50", []))
    names = model.model.names
    return {
        "mode": mode,
        "split": split,
        "data_yaml": data_yaml,
        "checkpoint": str(checkpoint.resolve()),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "fixed_threshold_micro": metrics.fixed_threshold_micro,
        "class_ap50": {str(names[int(cls)]): float(value) for cls, value in zip(indices, ap50)},
        "inference_ms_per_image": float(metrics.speed.get("inference", 0)),
        "parameters": sum(p.numel() for p in model.model.parameters()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "val", "predict"))
    parser.add_argument("--mode", choices=("m0", "m1", "m2", "m3"), default="m3")
    parser.add_argument("--dcn", choices=("auto", "on", "off"), default="auto",
                        help="DCN is on by default only for M3; off gives an M3 ablation")
    parser.add_argument("--gradient-control", choices=("auto", "on", "off"), default="auto",
                        help="Disable projection and both norm caps for the weighted-loss ablation")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model", type=Path, help="Pretrained checkpoint for training")
    parser.add_argument("--data", type=Path, help="Dataset YAML")
    parser.add_argument("--project", type=Path, help="Output directory")
    parser.add_argument("--device", default="0", help="Device index after CUDA_VISIBLE_DEVICES")
    parser.add_argument("--amp", action="store_true", help="Enable AMP for training (verify separately on the server)")
    parser.add_argument(
        "--verify-triplet-weight-now", action="store_true",
        help="One-epoch M1/M2/M3 smoke only: use configured Triplet weight without warm-up",
    )
    parser.add_argument("--source", type=Path, help="Image or directory for predict")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int, help="Training image size (multiple of 32)")
    parser.add_argument("--lr", type=float, help="Base training learning rate")
    parser.add_argument("--optimizer", type=str.lower,
                        choices=("auto", "sgd", "adamw", "adam", "adamax", "nadam", "radam", "rmsprop"))
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--lambda", dest="triplet_weight", type=float, help="Triplet loss weight in M1/M2/M3")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--fraction", type=float)
    parser.add_argument("--name", type=str)
    args = parser.parse_args()
    training_overrides = (args.imgsz, args.lr, args.optimizer, args.weight_decay, args.triplet_weight)
    if args.action != "train" and any(value is not None for value in training_overrides):
        parser.error("--imgsz, --lr, --optimizer, --weight-decay and --lambda are training options")
    if args.imgsz is not None and (args.imgsz <= 0 or args.imgsz % 32 != 0):
        parser.error("--imgsz must be a positive multiple of 32")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be positive and finite")
    if args.lr is not None and args.optimizer == "auto":
        parser.error("--optimizer auto chooses its own learning rate. Use an explicit optimizer with --lr")
    if args.weight_decay is not None and (not math.isfinite(args.weight_decay) or args.weight_decay < 0):
        parser.error("--weight-decay must be nonnegative and finite")
    if args.triplet_weight is not None:
        if args.mode == "m0":
            parser.error("--lambda requires M1, M2, or M3")
        if not math.isfinite(args.triplet_weight) or args.triplet_weight < 0:
            parser.error("--lambda must be nonnegative and finite")

    config = _load_config(args.config)
    if args.model is not None:
        config["model"] = str(args.model.resolve())
    if args.data is not None:
        config["data"] = str(args.data.resolve())
    if args.project is not None:
        config["train"]["project"] = str(args.project.resolve())
    if args.action != "train" and args.checkpoint is None:
        parser.error("--checkpoint is required for val and predict")
    if args.verify_triplet_weight_now and args.action != "train":
        parser.error("--verify-triplet-weight-now is available only for training smoke runs")
    if args.action == "predict" and args.source is None:
        parser.error("--source is required for predict")
    if args.action in {"train", "val"} and not Path(config["data"]).is_file():
        parser.error("Provide a valid dataset YAML with --data.")
    if args.action != "train" and not args.checkpoint.is_file():
        parser.error("The requested checkpoint file was not found.")
    if args.action == "train" and not Path(config["model"]).is_file():
        parser.error("Provide a local YOLO12m initialization checkpoint with --model.")
    if args.action == "train":
        settings = dict(config["train"])
        if settings.get('lambda_material', 0) != 0:
            parser.error("M0/M1/M2/M3 require lambda_material=0")
        settings['lambda_material'] = 0.0
        for key in ("epochs", "batch", "imgsz", "optimizer", "weight_decay", "seed", "workers", "fraction", "name"):
            value = getattr(args, key)
            if value is not None:
                settings[key] = value
        if args.lr is not None:
            if str(settings.get("optimizer", "auto")).lower() == "auto":
                settings["optimizer"] = "SGD"
            settings["lr0"] = args.lr
        settings.setdefault("name", args.mode)
        settings["device"] = args.device
        if args.amp:
            settings["amp"] = True
        if args.batch is not None:
            settings["nbs"] = args.batch  # keep initial FP32 runs free of gradient accumulation
        if args.verify_triplet_weight_now and (args.mode == "m0" or settings["epochs"] != 1):
            parser.error("--verify-triplet-weight-now requires M1/M2/M3 with --epochs 1")
        if str(settings.get("device")) != "0":
            raise ValueError("Expose one GPU with CUDA_VISIBLE_DEVICES and use internal device 0")
        physical_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        if not physical_gpu.isdecimal():
            raise ValueError("Each M3 process requires a single CUDA_VISIBLE_DEVICES index")
        # This Ultralytics fork rewrites the visibility mask from the device argument.
        # Pass through the selected physical index; it is still cuda:0 within the process.
        settings["device"] = physical_gpu
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for the initial comparable runs")
        model = YOLO(config["model"])
        forbidden = {type(module).__name__ for module in model.model.modules()
                     if any(token in type(module).__name__.lower()
                            for token in ('detectm', 'autoencoder', 'cbam', 'neighbor'))}
        if type(model.model.model[-1]) is not Detect or forbidden:
            parser.error("Use the standard YOLO12m initialization, without legacy experiment modules")
        active_triplet = None
        if args.dcn == 'on' and args.mode != 'm3':
            parser.error("Use --mode m3 for DCN; M0/M1/M2 names retain their original definitions")
        active_dcn = dict(config.get('dcn', {}))
        active_dcn['enabled'] = args.mode == 'm3' and args.dcn != 'off'
        if args.dcn == 'auto' and args.mode == 'm3':
            active_dcn['enabled'] = config.get('dcn', {}).get('enabled', True)
        dcn_config = DCNConfig(**active_dcn)
        if args.mode == "m0":
            model.train(data=config["data"], **settings)
        else:
            active_triplet = dict(config["triplet"])
            if args.triplet_weight is not None:
                active_triplet["weight"] = args.triplet_weight
            if args.verify_triplet_weight_now:
                active_triplet["warmup_epochs"] = 0
            active_triplet.pop('projection', None)
            if "feature_scales" in active_triplet and "feature_scale" in active_triplet:
                parser.error("Use either feature_scale or feature_scales in the Triplet config")
            config_class = MultiScaleTripletConfig if "feature_scales" in active_triplet else TripletConfig
            control_enabled = args.mode in {"m2", "m3"} if args.gradient_control == "auto" else args.gradient_control == "on"
            if not control_enabled and config_class is MultiScaleTripletConfig:
                active_triplet.update(max_aux_grad_ratio=None, per_level_cap_ratios=())
            triplet_config = config_class(**active_triplet, projection=control_enabled)
            active_triplet['projection'] = triplet_config.projection
            if isinstance(triplet_config, MultiScaleTripletConfig):
                active_triplet = asdict(triplet_config)
                active_triplet.pop("feature_scale")  # Single-scale legacy field is unused here.
            model.train(data=config["data"], trainer=partial(TripletTrainer, triplet_config=triplet_config,
                                                           dcn_config=dcn_config), **settings)
        run_dir = Path(model.trainer.save_dir)
        (run_dir / "minimal_experiment.json").write_text(
            json.dumps({"mode": args.mode, "pretrained": config["model"], "data": config["data"], "train": settings,
                        "triplet": active_triplet,
                        "dcn": active_dcn,
                        "verification_weight_now": args.verify_triplet_weight_now}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Completed {args.mode}; checkpoint: {run_dir / 'weights' / 'best.pt'}")
        return

    model = YOLO(str(args.checkpoint.resolve()))
    has_dcn = hasattr(model.model.model[-1], 'dcn_refinement')
    if args.dcn != 'auto' and (args.dcn == 'on') != has_dcn:
        parser.error("Inference DCN is stored in the checkpoint; requested flag disagrees")
    if args.action == "predict":
        results = model.predict(
            source=str(args.source), imgsz=config["train"]["imgsz"], device=args.device, half=False, save=True,
            project=config["train"]["project"], name=f"{args.mode}_predict",
        )
        print(f"Predicted {len(results)} image(s)")
        return
    metrics = model.val(
        validator=EvaluationValidator, data=config["data"], split=args.split, imgsz=config["train"]["imgsz"],
        conf=0.001, iou=0.50, max_det=300,
        batch=args.batch or config["train"]["batch"], device=args.device, half=False, plots=False,
        workers=args.workers if args.workers is not None else config["train"]["workers"],
        project=config["train"]["project"], name=f"{args.checkpoint.parent.parent.name}_{args.split}",
    )
    summary = _summary(model, metrics, args.mode, args.split, config["data"], args.checkpoint)
    output = args.checkpoint.resolve().parent.parent / f"minimal_summary_{args.split}_{args.config.parent.name}.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
