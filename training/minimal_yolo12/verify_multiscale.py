"""Analytic multi-scale checks and optional bounded real YOLO12m GPU checks."""

import argparse
import copy
import csv
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from .dcn import DCNConfig
from . import multiscale as module
from .multiscale import MultiScaleTripletConfig, MultiScaleTripletDetectionModel, adjust_auxiliary_gradient
from .trainer import TripletTrainer


class ToyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.tensor([float(i), 0.]).view(1, 2, 1, 1))
                                        for i in (1, 2, 3)])

    def forward(self, features):
        return sum((weight * feature).sum() for weight, feature in zip(self.weights, features))


def toy_model(config):
    model = MultiScaleTripletDetectionModel.__new__(MultiScaleTripletDetectionModel)
    nn.Module.__init__(model)
    model.source = nn.Parameter(torch.tensor([1., 2.]).view(1, 2, 1, 1))
    model.model = nn.ModuleList([ToyHead()])
    model.triplet_config = config
    model.triplet_step, model.steps_per_epoch, model.backward_scale = 0, 1, 1.0
    model._scale_hooks, model.last_aux = [], {}
    return model


class MultiScaleTests(unittest.TestCase):
    def test_configuration_validation_and_normalization(self):
        cfg = MultiScaleTripletConfig(feature_scales=["P5", "P3"], scale_weights=[1., 3.])
        self.assertEqual(cfg.scale_weights, (.25, .75))
        self.assertEqual(cfg.feature_scales, ("P5", "P3"))
        for kwargs in ({"feature_scales": []}, {"feature_scales": ["P3", "P3"]},
                       {"feature_scales": ["P2"]}, {"scale_weights": [1.]},
                       {"scale_weights": [0., 0., 0.]}, {"scale_weights": [1., -1., 1.]},
                       {"max_aux_grad_ratio": -1.}, {"max_aux_grad_ratio": float("nan")},
                       {"weight": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MultiScaleTripletConfig(**kwargs)

    def test_independent_gradient_cases(self):
        for gd, ga, projection, cap, expected in (
            ([1., 0.], [-3., 4.], True, .5, [0., .5]),
            ([1., 0.], [3., 4.], True, .5, [.3, .4]),
            ([1., 0.], [-3., 4.], False, None, [-3., 4.]),
            ([0., 0.], [3., 4.], True, 1., [0., 0.]),
            ([1., 0.], [-3., 4.], True, 0., [0., 0.]),
            ([1., 0.], [0., 0.], True, 1., [0., 0.]),
        ):
            with self.subTest(gd=gd, ga=ga, projection=projection, cap=cap):
                actual, stats = adjust_auxiliary_gradient(torch.tensor(gd), torch.tensor(ga), projection, cap)
                torch.testing.assert_close(actual, torch.tensor(expected))
                if projection:
                    self.assertGreaterEqual(stats["dot_after"], -1e-6)
                if cap is not None:
                    self.assertLessEqual(stats["aux_det_norm_ratio_after"], cap + 1e-6)
        ga = torch.tensor([float("inf"), 1.])
        actual, stats = adjust_auxiliary_gradient(torch.ones(2), ga, True, 1.)
        self.assertTrue(stats["nonfinite_gradient_pair"])
        self.assertFalse(stats["correction_applied"])
        self.assertTrue(torch.equal(actual, ga))

    def test_per_level_caps_use_joint_detection_norm(self):
        detection = (torch.tensor([3., 0.]), torch.tensor([0., 4.]), torch.zeros(2))
        auxiliary = (torch.tensor([-10., 20.]), torch.tensor([20., -10.]), torch.tensor([20., 0.]))
        config = MultiScaleTripletConfig(
            projection=True, projection_epsilon=1e-12,
            per_level_cap_ratios=(.18, .12, .08), max_aux_grad_ratio=None,
        )
        adjusted, _ = module.adjust_multiscale_gradients(detection, auxiliary, config)
        torch.testing.assert_close(torch.stack([grad.norm() for grad in adjusted]), torch.tensor([.90, .60, .40]))
        for gd, ga in zip(detection, adjusted):
            self.assertGreaterEqual(torch.dot(gd, ga).item(), -1e-6)

        capped, _ = module.adjust_multiscale_gradients(
            detection, auxiliary, replace(config, max_aux_grad_ratio=.20),
        )
        torch.testing.assert_close(torch.cat(capped).norm(), torch.tensor(1.0))

    @staticmethod
    def _run(config, scale=1., batch_size=2, count=2, repeats=1):
        model = toy_model(config)
        model.backward_scale = scale
        snapshots = []

        def detection_loss(model, batch, preds=None):
            p3 = model.source * 1.
            p4 = p3 * 2.
            p5 = p4 * 3.
            return batch_size * model.model[-1]([p3, p4, p5]), torch.zeros(3)

        def triplet_loss(feature, *args, **kwargs):
            feature.retain_grad()
            snapshots.append(feature)
            direction = feature.new_tensor([-100., 20.]).view_as(feature) if count else torch.zeros_like(feature)
            return (feature * direction).sum(), count, {"valid_images": int(count > 0), "violating_triplets": count}

        batch = {"img": torch.zeros(batch_size, 3, 1, 1)}
        with patch.object(DetectionModel, "loss", detection_loss), patch.object(module, "object_triplet_loss", triplet_loss):
            for _ in range(repeats):
                snapshots.clear()
                total, _items = model(batch)
                for feature in snapshots:
                    feature.grad = None
                (scale * total).backward()
                model.finish_backward()
        return model, snapshots, float(total.detach())

    def test_coupled_neck_boundaries_scaling_and_head_preservation(self):
        cfg = MultiScaleTripletConfig(weight=.3, warmup_epochs=0, projection=True, max_aux_grad_ratio=.5)
        ordinary, _raw, raw_loss = self._run(replace(cfg, projection=False, max_aux_grad_ratio=None))
        for scale, repeats in ((1., 1), (128., 1), (8., 2)):
            model, features, loss = self._run(cfg, scale=scale, repeats=repeats)
            self.assertEqual(loss, raw_loss)
            expected_source = torch.zeros_like(model.source)
            for index, (feature, multiplier) in enumerate(zip(features, (1., 2., 6.))):
                gd = feature.new_tensor([2. * (index + 1), 0.]).view_as(feature)
                ga = .3 * 2. / 3. * feature.new_tensor([-100., 20.]).view_as(feature)
                adjusted, _ = adjust_auxiliary_gradient(gd, ga, True, .5)
                expected = scale * (gd + adjusted)
                torch.testing.assert_close(feature.grad, expected)
                expected_source += repeats * multiplier * expected
                prefix = f"p{index + 3}_"
                self.assertEqual(model.last_aux[prefix + "projected"], 1)
                self.assertLessEqual(model.last_aux[prefix + "aux_det_norm_ratio_after"], .500001)
                torch.testing.assert_close(model.model[-1].weights[index].grad,
                                           ordinary.model[-1].weights[index].grad * scale * repeats)
            torch.testing.assert_close(model.source.grad, expected_source)
            self.assertEqual(len(model._scale_hooks), 0)

    def test_no_triplets_zero_weight_and_zero_scale_weight(self):
        for cfg, count in ((MultiScaleTripletConfig(weight=0., warmup_epochs=0), 2),
                           (MultiScaleTripletConfig(warmup_epochs=0), 0)):
            model, _features, _loss = self._run(cfg, count=count)
            torch.testing.assert_close(model.source.grad.flatten(), torch.tensor([46., 0.]))
            self.assertFalse(model.last_aux["correction_applied"])
        cfg = MultiScaleTripletConfig(warmup_epochs=0, scale_weights=(0., 0., 1.))
        model, _features, _loss = self._run(cfg)
        self.assertEqual(model.last_aux["p3_tri_norm_before"], 0.)
        self.assertEqual(model.last_aux["p4_tri_norm_before"], 0.)
        self.assertGreater(model.last_aux["p5_tri_norm_before"], 0.)

    def test_epoch_scale_logging_and_hook_cleanup(self):
        model, _features, _loss = self._run(MultiScaleTripletConfig(warmup_epochs=0))
        with tempfile.TemporaryDirectory() as directory:
            trainer = SimpleNamespace(model=model, epoch=0, save_dir=directory,
                                      aux_rows=[dict(model.last_aux, epoch=1, batch_index=1)])
            TripletTrainer._on_epoch_end(trainer)
            with (Path(directory) / "triplet_scale_metrics.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["scale"] for row in rows], ["P3", "P4", "P5"])
            self.assertEqual([int(row["valid_triplets"]) for row in rows], [2, 2, 2])
        feature = model.source * 1.
        handle = feature.register_hook(lambda grad: grad)
        model._scale_hooks = [(handle, {"fired": False})]
        with self.assertRaises(RuntimeError):
            model.finish_backward()
        self.assertEqual(model._scale_hooks, [])


def real_model_check(device):
    """Small synthetic batch; never starts a dataset run or a training epoch."""
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device(device)
    source = YOLO("yolo12m.pt").model
    config = MultiScaleTripletConfig(weight=.1, warmup_epochs=0, margin=2., projection=True, max_aux_grad_ratio=1.)
    model = MultiScaleTripletDetectionModel(source.yaml, nc=4, verbose=False, triplet_config=config,
                                          dcn_config=DCNConfig(enabled=True)).to(device).train()
    model.load(source, verbose=False)
    model.args = SimpleNamespace(box=7.5, cls=.5, dfl=1.5, lambda_material=0.)
    batch = dict(img=torch.rand(2, 3, 64, 64, device=device),
                 cls=torch.tensor([[0.], [0.]], device=device), batch_idx=torch.tensor([0., 0.], device=device),
                 bboxes=torch.tensor([[.3, .3, .1, .1], [.7, .7, .1, .1]], device=device),
                 valid_mask=torch.ones(2, 64, 64, dtype=torch.bool, device=device),
                 im_file=["multiscale-synthetic-0", "multiscale-synthetic-1"])
    initial = copy.deepcopy(model.state_dict())
    records, ordinary_head = [], None
    modes = [(False, False, None), (True, False, 1.), (True, False, .1)]
    if device.type == "cuda":
        modes.append((True, True, .1))
    for enabled, amp, cap in modes:
        model.load_state_dict(initial)
        model.zero_grad(set_to_none=True)
        model.triplet_config = replace(config, projection=enabled, max_aux_grad_ratio=cap)
        model.backward_scale = 8. if amp else 1.
        features, expected = [], []
        real_triplet, real_adjust = module.object_triplet_loss, module.adjust_auxiliary_gradient

        def capture(feature, *args, **kwargs):
            feature.retain_grad()
            features.append(feature)
            return real_triplet(feature, *args, **kwargs)

        def capture_adjust(gd, ga, *args, **kwargs):
            adjusted, stats = real_adjust(gd, ga, *args, **kwargs)
            expected.append((gd + adjusted).detach().clone() * model.backward_scale)
            return adjusted, stats

        with patch.object(module, "object_triplet_loss", capture), patch.object(module, "adjust_auxiliary_gradient", capture_adjust):
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss, _ = model(batch)
        self_stats = model.last_aux.copy()
        assert len(features) == len(expected) == 3
        for feature in features:
            feature.grad = None
        (model.backward_scale * loss).backward()
        model.finish_backward()
        errors = []
        for index, (feature, target) in enumerate(zip(features, expected)):
            torch.testing.assert_close(feature.grad, target, atol=1e-5, rtol=2e-3)
            errors.append(float((feature.grad - target).norm() / target.norm().clamp_min(1e-12)))
            assert self_stats[f"p{index + 3}_triplets"] == 2
            assert self_stats[f"p{index + 3}_tri_norm_before"] > 0
            if enabled:
                assert self_stats[f"p{index + 3}_aux_det_norm_ratio_after"] <= cap + 1e-5
                assert self_stats[f"p{index + 3}_dot_after"] >= -1e-6
                if cap == .1:
                    assert self_stats[f"p{index + 3}_capped"] == 1
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        head_grad = {name: p.grad.detach().clone() for name, p in model.model[-1].named_parameters()
                     if not name.startswith("dcn_refinement") and p.grad is not None}
        if not enabled:
            ordinary_head = head_grad
        elif not amp:
            for name in head_grad:
                torch.testing.assert_close(head_grad[name], ordinary_head[name], atol=2e-5, rtol=2e-3)
        for refiner in model.model[-1].dcn_refinement:
            assert refiner.offset.weight.grad.norm() > 0
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(model.backward_scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        torch.optim.SGD(model.parameters(), lr=.001).step()
        records.append(dict(projection=enabled, amp=amp, max_aux_grad_ratio=cap, loss=float(loss.detach()),
                            feature_gradient_relative_errors=errors, stats=self_stats))
    model.eval()
    step = model.triplet_step
    with torch.no_grad():
        reference = model(batch["img"])[0]
    assert model.triplet_step == step and not model._scale_hooks
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "multiscale.pt"
        torch.save({"model": copy.deepcopy(model)}, path)
        restored = torch.load(path, map_location=device, weights_only=False)["model"].eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(batch["img"])[0], reference)
        assert isinstance(restored.triplet_config, MultiScaleTripletConfig)
    return dict(runtime=dict(torch=torch.__version__, torchvision=__import__("torchvision").__version__,
                             device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                             ultralytics_file=__import__("ultralytics").__file__),
                config=asdict(config), batch_shape=list(batch["img"].shape), checks=records,
                checkpoint_reload=True, inference_skips_triplet=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Also check the actual YOLO12m model")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MultiScaleTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    report = dict(analytic_tests=result.testsRun, analytic_passed=True)
    if args.device:
        report["real_model"] = real_model_check(args.device)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
