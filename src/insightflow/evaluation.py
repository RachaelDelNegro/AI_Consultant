"""Binary-classification metrics, calibration, and threshold tradeoffs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class CalibrationPoint:
    mean_predicted_probability: float
    observed_rate: float
    sample_count: int


@dataclass(frozen=True)
class BinaryMetrics:
    threshold: float
    samples: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    brier_score: float
    expected_calibration_error: float
    predicted_positive_rate: float
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "roc_auc": self.roc_auc,
            "brier_score": self.brier_score,
            "expected_calibration_error": self.expected_calibration_error,
            "predicted_positive_rate": self.predicted_positive_rate,
        }

    @property
    def confusion_matrix(self) -> np.ndarray:
        return np.array(
            [[self.true_negative, self.false_positive], [self.false_negative, self.true_positive]],
            dtype=int,
        )


@dataclass(frozen=True)
class EvaluationResult:
    metrics: BinaryMetrics
    calibration_points: tuple[CalibrationPoint, ...]


def encode_binary_target(target: pd.Series, positive_target: Any) -> np.ndarray:
    """Encode an explicitly selected positive class as one."""

    if target.isna().any():
        raise ValueError("Target contains missing values; filter unlabeled rows before encoding.")
    unique = pd.unique(target)
    if len(unique) != 2:
        raise ValueError(f"Binary target requires exactly two classes; found {len(unique)}.")
    string_values = {str(value) for value in unique}
    if str(positive_target) not in string_values:
        raise ValueError(f"Positive class {positive_target!r} is not present in the target.")
    return (target.astype(str).to_numpy() == str(positive_target)).astype(int)


def _calibration_points(
    y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10
) -> tuple[tuple[CalibrationPoint, ...], float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(probabilities, edges[1:-1], right=False), 0, n_bins - 1)
    points: list[CalibrationPoint] = []
    weighted_error = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        count = int(mask.sum())
        if not count:
            continue
        mean_probability = float(probabilities[mask].mean())
        observed_rate = float(y_true[mask].mean())
        points.append(CalibrationPoint(mean_probability, observed_rate, count))
        weighted_error += count * abs(observed_rate - mean_probability)
    ece = weighted_error / max(len(y_true), 1)
    return tuple(points), float(ece)


def evaluate_probabilities(
    y_true: Iterable[int],
    probabilities: Iterable[float],
    *,
    threshold: float = 0.5,
    n_calibration_bins: int = 10,
) -> EvaluationResult:
    """Evaluate probabilities at a decision threshold while retaining calibration."""

    y = np.asarray(list(y_true), dtype=int)
    probability = np.asarray(list(probabilities), dtype=float)
    if len(y) != len(probability) or not len(y):
        raise ValueError("Targets and probabilities must have equal, non-zero length.")
    if not 0.0 < threshold < 1.0:
        raise ValueError("Threshold must be strictly between zero and one.")
    if np.any(~np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities must be finite values between zero and one.")

    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    points, ece = _calibration_points(y, probability, n_bins=n_calibration_bins)
    metrics = BinaryMetrics(
        threshold=float(threshold),
        samples=len(y),
        accuracy=float(accuracy_score(y, prediction)),
        precision=float(precision_score(y, prediction, zero_division=0)),
        recall=float(recall_score(y, prediction, zero_division=0)),
        f1=float(f1_score(y, prediction, zero_division=0)),
        roc_auc=float(roc_auc_score(y, probability)),
        brier_score=float(brier_score_loss(y, probability)),
        expected_calibration_error=ece,
        predicted_positive_rate=float(prediction.mean()),
        true_negative=int(tn),
        false_positive=int(fp),
        false_negative=int(fn),
        true_positive=int(tp),
    )
    return EvaluationResult(metrics=metrics, calibration_points=points)


def threshold_tradeoffs(
    y_true: Iterable[int],
    probabilities: Iterable[float],
    *,
    thresholds: Iterable[float] | None = None,
    false_positive_cost: float = 1.0,
    false_negative_cost: float = 5.0,
) -> pd.DataFrame:
    """Evaluate operating points using user-supplied relative error costs."""

    if false_positive_cost < 0 or false_negative_cost < 0:
        raise ValueError("Error costs cannot be negative.")
    candidates = list(thresholds) if thresholds is not None else np.linspace(0.05, 0.95, 37)
    rows: list[dict[str, float | int]] = []
    for threshold in candidates:
        metrics = evaluate_probabilities(y_true, probabilities, threshold=float(threshold)).metrics
        total_cost = (
            metrics.false_positive * false_positive_cost
            + metrics.false_negative * false_negative_cost
        )
        rows.append(
            {
                "threshold": float(threshold),
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "false_positives": metrics.false_positive,
                "false_negatives": metrics.false_negative,
                "predicted_positive_rate": metrics.predicted_positive_rate,
                "relative_cost": float(total_cost),
                "cost_per_1000": float(total_cost / metrics.samples * 1000),
            }
        )
    return pd.DataFrame(rows)


def select_cost_sensitive_threshold(
    y_true: Iterable[int],
    probabilities: Iterable[float],
    *,
    false_positive_cost: float = 1.0,
    false_negative_cost: float = 5.0,
) -> tuple[float, pd.DataFrame]:
    """Select the lowest-cost validation threshold, breaking ties by F1."""

    table = threshold_tradeoffs(
        y_true,
        probabilities,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
    )
    ordered = table.sort_values(["relative_cost", "f1"], ascending=[True, False])
    return float(ordered.iloc[0]["threshold"]), table
