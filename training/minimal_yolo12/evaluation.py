"""Evaluate AP over the confidence sweep and box counts at confidence 0.50."""

from ultralytics.models.yolo.detect import DetectionValidator


class EvaluationValidator(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.fixed_true_positives = 0
        self.fixed_predictions = 0
        self.fixed_targets = 0

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for index, pred in enumerate(preds):
            target = self._prepare_batch(index, batch)
            keep = pred["conf"] >= 0.50
            filtered = {name: values[keep] for name, values in pred.items()}
            prepared = self._prepare_pred(filtered, target)
            self.fixed_targets += len(target["cls"])
            self.fixed_predictions += len(prepared["cls"])
            if len(target["cls"]) and len(prepared["cls"]):
                matches = self._process_batch(prepared, target)["tp"]
                self.fixed_true_positives += int(matches[:, 0].sum())

    def finalize_metrics(self):
        super().finalize_metrics()
        tp = self.fixed_true_positives
        predicted, targets = self.fixed_predictions, self.fixed_targets
        precision = tp / predicted if predicted else 0.0
        recall = tp / targets if targets else 0.0
        self.metrics.fixed_threshold_micro = {
            "confidence": 0.50,
            "matching_iou": 0.50,
            "true_positives": tp,
            "false_positives": predicted - tp,
            "false_negatives": targets - tp,
            "precision": precision,
            "recall": recall,
            "f1": 2 * tp / (predicted + targets) if predicted + targets else 0.0,
        }
