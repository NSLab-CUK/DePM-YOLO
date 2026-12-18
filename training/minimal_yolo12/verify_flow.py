"""Regression tests for batch sampling and multi-scale detection-reference budgets."""

import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .batch_triplet import build_batch_triplet_plan, batch_object_triplet_loss
from .multiscale import MultiScaleTripletConfig, adjust_auxiliary_gradient, adjust_multiscale_gradients
from .verify_multiscale import toy_model
from .trainer import TripletTrainer
from . import multiscale as module
from ultralytics.nn.tasks import DetectionModel


def batch_fixture(classes=(0, 1, 2, 3), images=2, names=None):
    boxes = [[.2, .2, .1, .1], [.7, .2, .1, .1], [.2, .7, .1, .1], [.7, .7, .1, .1]]
    return dict(img=torch.zeros(images, 3, 64, 64), valid_mask=torch.ones(images, 64, 64, dtype=torch.bool),
                batch_idx=torch.tensor([i for i in range(images) for _ in classes], dtype=torch.float32),
                cls=torch.tensor(list(classes) * images, dtype=torch.float32).view(-1, 1),
                bboxes=torch.tensor([boxes[i] for _ in range(images) for i in range(len(classes))]),
                im_file=names or [f"scan_{i}.png" for i in range(images)])


class FlowTests(unittest.TestCase):
    def test_all_classes_get_cross_image_positives(self):
        batch = batch_fixture()
        plan = build_batch_triplet_plan(batch)
        torch.manual_seed(1)
        features = torch.randn(2, 8, 16, 16, requires_grad=True)
        loss, count, info = batch_object_triplet_loss(features, batch, margin=2., plan=plan)
        self.assertEqual(count, 8)
        self.assertEqual(info["positive_cross_image"], 8)
        for cls in range(4):
            self.assertEqual(info[f"class_{cls}_triplets"], 2)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(features.grad).all()))
        self.assertTrue(bool((features.grad.abs().sum((1, 2, 3)) > 0).all()))
        self.assertEqual(info["negative_gt"] + info["negative_background"], 8)

    def test_gaussian_copies_and_self_pairs_are_excluded(self):
        batch = batch_fixture(names=["scan.png", "scan_gn1.png"])
        plan = build_batch_triplet_plan(batch)
        self.assertFalse(bool(plan.positive_mask.any()))
        feature = torch.rand(2, 4, 8, 8, requires_grad=True)
        loss, count, _ = batch_object_triplet_loss(feature, batch, .2, plan=plan)
        self.assertEqual(count, 0)
        loss.backward()
        self.assertEqual(float(feature.grad.norm()), 0.)

    def test_same_image_fallback_and_gt_negatives_without_background(self):
        batch = batch_fixture(classes=(0, 0, 1), images=1)
        batch["valid_mask"].zero_()
        plan = build_batch_triplet_plan(batch)
        loss, count, info = batch_object_triplet_loss(torch.rand(1, 4, 16, 16, requires_grad=True), batch, 2., plan=plan)
        self.assertEqual(count, 2)
        self.assertEqual(info["negative_gt"], 2)
        self.assertEqual(info["positive_cross_image"], 0)
        self.assertTrue(bool(torch.isfinite(loss)))

    def test_no_gt_no_positive_and_invalid_mask(self):
        for classes, images in (((), 1), ((0,), 1)):
            batch = batch_fixture(classes, images)
            feature = torch.rand(images, 4, 8, 8, requires_grad=True)
            loss, count, _ = batch_object_triplet_loss(feature, batch, .2)
            self.assertEqual(count, 0)
            loss.backward()
            self.assertEqual(float(feature.grad.norm()), 0.)
        batch.pop("valid_mask")
        with self.assertRaises(ValueError):
            build_batch_triplet_plan(batch)

    def test_hard_positive_and_negative_selection(self):
        batch = batch_fixture(classes=(0,), images=3)
        plan = build_batch_triplet_plan(batch)
        # GT embeddings: [1,0], [0,1], [-1,0]. All backgrounds: [1,0].
        # Hard positive distances: 2, sqrt(2), 2; negative distances: 0, sqrt(2), 2.
        pooled = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [1., 0.], [1., 0.], [1., 0.]])[:, :, None, None]
        with patch("minimal_yolo12.batch_triplet.roi_align", return_value=pooled):
            loss, count, info = batch_object_triplet_loss(torch.ones(3, 2, 8, 8), batch, .2, plan=plan)
        self.assertEqual(count, 3)
        self.assertAlmostEqual(float(loss), (2.2 + .2 + .2) / 3, places=6)
        self.assertEqual(info["negative_background"], 3)

    def test_small_detection_gradient_is_fully_projected(self):
        adjusted, stats = adjust_auxiliary_gradient(torch.tensor([3e-6, 0.]), torch.tensor([-1., 2.]), True, None)
        torch.testing.assert_close(adjusted, torch.tensor([0., 2.]))
        self.assertGreaterEqual(stats["cos_after"], -1e-6)

    def test_reference_floor_preserves_weak_scale_and_joint_budget(self):
        config = MultiScaleTripletConfig(projection=True, gradient_reference_floor=.1)
        gd = [torch.tensor([1., 0.]), torch.tensor([.1, 0.]), torch.tensor([3e-6, 0.])]
        ga = [torch.zeros(2), torch.zeros(2), torch.tensor([0., .02])]
        new, rows = adjust_multiscale_gradients(gd, ga, config)
        old, _ = adjust_multiscale_gradients(gd, ga, replace(config, gradient_reference_floor=0.))
        self.assertGreater(float(new[2].norm()), 1000 * float(old[2].norm()))
        self.assertTrue(rows[2]["reference_floor_used"])
        ga = [torch.tensor([0., 10.])] * 3
        new, rows = adjust_multiscale_gradients(gd, ga, replace(config, gradient_reference_floor=1.))
        norm = torch.linalg.vector_norm(torch.stack([value.norm() for value in new]))
        det = torch.linalg.vector_norm(torch.stack([value.norm() for value in gd]))
        self.assertLessEqual(float(norm), float(det) + 1e-6)
        self.assertTrue(rows[2]["global_capped"])
        for row in rows:
            self.assertGreaterEqual(row["cos_after"], -1e-6)

    def test_zero_reference_zero_budget_nonfinite_and_config(self):
        cfg = MultiScaleTripletConfig(projection=True, gradient_reference_floor=.1)
        zeros = [torch.zeros(2)] * 3
        ga = [torch.ones(2)] * 3
        adjusted, _ = adjust_multiscale_gradients(zeros, ga, cfg)
        self.assertTrue(all(value.norm() == 0 for value in adjusted))
        gd = [torch.ones(2)] * 3
        adjusted, _ = adjust_multiscale_gradients(gd, ga, replace(cfg, max_aux_grad_ratio=0.))
        self.assertTrue(all(value.norm() == 0 for value in adjusted))
        adjusted, rows = adjust_multiscale_gradients(gd, [ga[0], ga[1], torch.tensor([float('inf'), 0.])], cfg)
        self.assertTrue(rows[2]["nonfinite_gradient_pair"])
        for kwargs in ({"sampling": "bad"}, {"gradient_reference_floor": -1.}, {"gradient_reference_floor": float('nan')}):
            with self.assertRaises(ValueError):
                MultiScaleTripletConfig(**kwargs)

    def test_actual_hooks_use_joint_adjustment_and_preserve_head(self):
        cfg = MultiScaleTripletConfig(weight=.3, warmup_epochs=0, projection=True,
                                     gradient_reference_floor=.1, max_aux_grad_ratio=.2)
        model = toy_model(cfg)
        model.backward_scale = 128.
        features, gd_probes, ga_probes, final = [], [], [], []

        def detection(model, batch):
            p3 = model.source * 1.
            p4 = p3 * 2.
            p5 = p4 * 3.
            return 2. * model.model[-1]([p3, p4, p5]), torch.zeros(3)

        def triplet(feature, *args, **kwargs):
            feature.retain_grad(); features.append(feature)
            return (feature * feature.new_tensor([-100., 20.]).view_as(feature)).sum(), 2, dict(valid_images=1, violating_triplets=2)

        original = module.adjust_multiscale_gradients

        def capture(gd, ga, config):
            adjusted, rows = original(gd, ga, config)
            gd_probes.extend(gd); ga_probes.extend(ga); final.extend(adjusted)
            return adjusted, rows

        with patch.object(DetectionModel, "loss", detection), patch.object(module, "object_triplet_loss", triplet), \
                patch.object(module, "adjust_multiscale_gradients", capture):
            loss, _ = model(dict(img=torch.zeros(2, 3, 1, 1)))
        for feature in features:
            feature.grad = None
        (128. * loss).backward(); model.finish_backward()
        for i, feature in enumerate(features):
            torch.testing.assert_close(feature.grad / 128., gd_probes[i] + final[i])
            expected_head = 2. * (1., 2., 6.)[i] * model.source.detach() * 128.
            torch.testing.assert_close(model.model[-1].weights[i].grad, expected_head)
        self.assertFalse(model._scale_hooks)

    def test_per_class_epoch_logging(self):
        cfg = MultiScaleTripletConfig(sampling="batch_hard", warmup_epochs=0)
        model = toy_model(cfg)
        # Obtain ordinary numeric diagnostics, then attach known class counts.
        from .verify_multiscale import MultiScaleTests
        base, _, _ = MultiScaleTests._run(replace(cfg, sampling="same_image"))
        row = base.last_aux.copy()
        for scale in cfg.feature_scales:
            for cls in range(4):
                row.update({f"{scale.lower()}_class_{cls}_triplets": 2,
                            f"{scale.lower()}_class_{cls}_violating_triplets": 1,
                            f"{scale.lower()}_class_{cls}_valid_images": 2})
        model.last_aux = row
        with tempfile.TemporaryDirectory() as directory:
            trainer = SimpleNamespace(model=model, epoch=0, save_dir=directory,
                                      aux_rows=[dict(row, epoch=1, batch_index=1)])
            TripletTrainer._on_epoch_end(trainer)
            with (Path(directory) / "triplet_class_metrics.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 12)
            self.assertEqual({int(r["class_id"]) for r in rows}, {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main(verbosity=2)
