"""Minimal DetectionTrainer extension for training-only triplet diagnostics."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import torch

from ultralytics.models.yolo.detect import DetectionTrainer

from .model import TripletConfig, TripletDetectionModel
from .dcn import DCNConfig
from .multiscale import MultiScaleTripletConfig, MultiScaleTripletDetectionModel


class TripletTrainer(DetectionTrainer):
    def __init__(self, *args, triplet_config: TripletConfig, dcn_config: DCNConfig | None = None, **kwargs):
        self.triplet_config = triplet_config
        self.dcn_config = dcn_config or DCNConfig()
        self.aux_rows = []
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_start", self._on_train_start)
        self.add_callback("on_train_epoch_start", self._on_epoch_start)
        self.add_callback("on_train_batch_start", self._on_batch_start)
        self.add_callback("on_train_batch_end", self._on_batch_end)
        self.add_callback("on_train_epoch_end", self._on_epoch_end)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model_class = MultiScaleTripletDetectionModel if isinstance(self.triplet_config, MultiScaleTripletConfig) else TripletDetectionModel
        model = model_class(
            cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose,
            triplet_config=self.triplet_config, dcn_config=self.dcn_config
        )
        if weights:
            model.load(weights)
        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            if any(getattr(self.args, name, 0) for name in ("mosaic", "mixup", "cutmix", "copy_paste")):
                raise ValueError("Triplet valid-region tracking requires image mixing to be disabled")
            if self.args.multi_scale:
                raise ValueError("Triplet valid-region tracking requires multi_scale=False")
            for label in dataset.labels:
                label["_triplet_track_valid"] = True
        return dataset

    @staticmethod
    def _on_train_start(trainer):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            raise NotImplementedError("M1/M2/M3 support single-GPU training only")
        trainer.model.steps_per_epoch = len(trainer.train_loader)

    @staticmethod
    def _on_batch_start(trainer):
        trainer.model.backward_scale = float(trainer.scaler.get_scale())

    @staticmethod
    def _on_epoch_start(trainer):
        trainer.model.triplet_step = trainer.epoch * len(trainer.train_loader)

    @staticmethod
    def _on_batch_end(trainer):
        trainer.model.finish_backward()
        row = trainer.model.last_aux.copy()
        row["epoch"] = trainer.epoch + 1
        row["batch_index"] = len(trainer.aux_rows) + 1
        trainer.aux_rows.append(row)

    @staticmethod
    def _on_epoch_end(trainer):
        trainer.model.finish_backward()
        rows = trainer.aux_rows
        trainer.aux_rows = []
        if not rows:
            return
        batch_path = Path(trainer.save_dir) / "triplet_batch_metrics.csv"
        with batch_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            if file.tell() == 0:
                writer.writeheader()
            writer.writerows(rows)
        values = defaultdict(float)
        for row in rows:
            for key, value in row.items():
                values[key] += value
        n = len(rows)
        images = values["batch_size"]
        pairs = values["gradient_pair"]
        pair_rows = [row for row in rows if row["gradient_pair"]]
        valid_batches = sum(row["triplets"] > 0 for row in rows)
        valid_triplets = values["triplets"]
        violating = values["violating_triplets"]
        mean_triplet = sum(row["triplet_loss"] * row["triplets"] for row in rows) / valid_triplets if valid_triplets else 0.0
        result = {
            "epoch": trainer.epoch + 1,
            "batches": n,
            "images": int(images),
            "valid_batches": valid_batches,
            "valid_batch_ratio": valid_batches / n,
            "valid_images": int(values["valid_images"]),
            "valid_image_ratio": values["valid_images"] / images,
            "valid_triplets": int(valid_triplets),
            "triplet_reduction_denominator": int(valid_triplets),
            "violating_triplets": int(violating),
            "margin_violation_ratio": violating / valid_triplets if valid_triplets else 0.0,
            "mean_detection_loss_per_image": values["detection_loss_returned"] / images,
            "mean_triplet_loss_per_valid_triplet": mean_triplet,
            "mean_weighted_triplet_loss_per_image": values["weighted_triplet_loss_returned"] / images,
            "mean_lambda_eff_by_image": sum(row["lambda_eff"] * row["batch_size"] for row in rows) / images,
            "mean_det_norm_over_gradient_pairs": sum(row["det_norm"] for row in pair_rows) / pairs if pairs else 0.0,
            "mean_tri_norm_before_over_gradient_pairs": sum(row["tri_norm_before"] for row in pair_rows) / pairs if pairs else 0.0,
            "mean_tri_norm_after_over_gradient_pairs": sum(row["tri_norm_after"] for row in pair_rows) / pairs if pairs else 0.0,
            "mean_weighted_tri_det_norm_ratio": sum(row["weighted_tri_det_norm_ratio"] for row in pair_rows) / pairs if pairs else 0.0,
            "mean_dot_before_over_gradient_pairs": values["dot_before"] / pairs if pairs else 0.0,
            "mean_dot_after_over_gradient_pairs": values["dot_after"] / pairs if pairs else 0.0,
            "mean_cos_before_over_gradient_pairs": values["cos_before"] / pairs if pairs else 0.0,
            "mean_cos_after_over_gradient_pairs": values["cos_after"] / pairs if pairs else 0.0,
            "gradient_pairs": int(pairs),
            "conflict_batches": int(values["conflict"]),
            "conflict_ratio": values["conflict"] / pairs if pairs else 0.0,
            "projected_batches": int(values["projected"]),
            "projection_ratio_of_conflicts": values["projected"] / values["conflict"] if values["conflict"] else 0.0,
            "nonfinite_gradient_pairs": int(values['nonfinite_gradient_pair']),
        }
        path = Path(trainer.save_dir) / "triplet_metrics.csv"
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=result.keys())
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(result)
        if isinstance(trainer.model.triplet_config, MultiScaleTripletConfig):
            scale_rows = []
            for name in trainer.model.triplet_config.feature_scales:
                prefix = name.lower() + "_"
                selected = [{key[len(prefix):]: value for key, value in row.items() if key.startswith(prefix)}
                            for row in rows]
                scale_pairs = sum(row["gradient_pair"] for row in selected)
                triplets = sum(row["triplets"] for row in selected)
                record = dict(epoch=trainer.epoch + 1, scale=name, batches=n, images=int(images),
                              valid_triplets=triplets, gradient_pairs=scale_pairs,
                              violating_triplets=sum(row["violating_triplets"] for row in selected),
                              conflict_batches=sum(row["conflict"] for row in selected),
                              projected_batches=sum(row["projected"] for row in selected),
                              capped_batches=sum(row["capped"] for row in selected),
                              nonfinite_gradient_pairs=sum(row["nonfinite_gradient_pair"] for row in selected),
                              mean_triplet_loss_per_valid_triplet=(
                                  sum(row["triplet_loss"] * row["triplets"] for row in selected) / triplets if triplets else 0.0),
                              mean_weighted_triplet_loss_per_image=(
                                  sum(row["weighted_triplet_loss_returned"] for row in selected) / images))
                for key in ("det_norm", "tri_norm_before", "tri_norm_after", "weighted_tri_det_norm_ratio",
                            "aux_det_norm_ratio_after", "reference_det_norm", "aux_reference_norm_ratio_after",
                            "cos_before", "cos_after"):
                    record[f"mean_{key}_over_gradient_pairs"] = (
                        sum(row[key] for row in selected if row["gradient_pair"]) / scale_pairs if scale_pairs else 0.0)
                scale_rows.append(record)
            with (Path(trainer.save_dir) / "triplet_scale_metrics.csv").open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=scale_rows[0].keys())
                if file.tell() == 0:
                    writer.writeheader()
                writer.writerows(scale_rows)
            if getattr(trainer.model.triplet_config, "sampling", "same_image") == "batch_hard":
                class_rows = []
                for scale in trainer.model.triplet_config.feature_scales:
                    prefix = scale.lower() + "_class_"
                    class_ids = sorted({int(key[len(prefix):].split("_")[0]) for key in rows[0]
                                        if key.startswith(prefix)})
                    for cls in class_ids:
                        base = f"{prefix}{cls}_"
                        triplets = sum(row[base + "triplets"] for row in rows)
                        violations = sum(row[base + "violating_triplets"] for row in rows)
                        class_rows.append(dict(epoch=trainer.epoch + 1, scale=scale, class_id=cls,
                                               triplets=triplets, violating_triplets=violations,
                                               margin_violation_ratio=violations / triplets if triplets else 0.,
                                               valid_image_exposures=sum(row[base + "valid_images"] for row in rows),
                                               valid_batches=sum(row[base + "triplets"] > 0 for row in rows)))
                with (Path(trainer.save_dir) / "triplet_class_metrics.csv").open("a", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=class_rows[0].keys())
                    if file.tell() == 0:
                        writer.writeheader()
                    writer.writerows(class_rows)
