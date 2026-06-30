"""Protected-attribute fairness screening and business-segment performance audits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


AttributeKind = Literal["protected", "business"]

DEFAULT_DISPARITY_THRESHOLDS = {
    "demographic_parity_difference": 0.10,
    "equal_opportunity_difference": 0.10,
    "false_positive_rate_difference": 0.10,
    "calibration_difference": 0.05,
}

METRIC_EXPLANATIONS = {
    "demographic_parity_difference": (
        "The gap between the highest and lowest predicted churn rates. It shows whether groups are "
        "flagged at different rates, without accounting for differences in actual churn."
    ),
    "equal_opportunity_difference": (
        "The gap between the highest and lowest recall rates. It shows whether actual churners are "
        "identified at different rates across groups."
    ),
    "false_positive_rate_difference": (
        "The gap between the highest and lowest false-positive rates. It shows whether customers who "
        "did not churn are incorrectly flagged at different rates."
    ),
    "calibration_difference": (
        "The gap in signed calibration error across groups. Signed error is average predicted "
        "probability minus actual churn rate; positive values indicate average over-estimation."
    ),
}


@dataclass(frozen=True)
class DisparityResult:
    metric: str
    display_name: str
    value: float
    review_threshold: float
    flagged: bool
    explanation: str


@dataclass(frozen=True)
class AuditWarning:
    severity: str
    code: str
    message: str


@dataclass
class GroupAudit:
    attribute: str
    display_name: str
    attribute_kind: AttributeKind
    metrics: pd.DataFrame
    disparities: tuple[DisparityResult, ...]
    warnings: tuple[AuditWarning, ...]


def band_age(age: pd.Series) -> pd.Series:
    """Create stable, documented age bands and retain invalid values as a group."""

    numeric = pd.to_numeric(age, errors="coerce")
    bands = pd.cut(
        numeric,
        bins=[-np.inf, 24, 34, 44, 54, np.inf],
        labels=["Under 25", "25–34", "35–44", "45–54", "55 and over"],
        include_lowest=True,
        right=True,
    )
    return bands.astype("string").fillna("Missing or invalid")


def _safe_rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def calculate_group_metrics(
    group_values: pd.Series,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Calculate group outcome, error-rate, and calibration summaries."""

    y = np.asarray(y_true, dtype=int)
    probability = np.asarray(probabilities, dtype=float)
    if len(group_values) != len(y) or len(y) != len(probability) or not len(y):
        raise ValueError("Groups, targets, and probabilities must have equal, non-zero length.")
    if not 0.0 < threshold < 1.0:
        raise ValueError("Threshold must be strictly between zero and one.")
    if np.any(~np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities must be finite values between zero and one.")

    groups = group_values.astype("string").fillna("Missing")
    prediction = (probability >= threshold).astype(int)
    working = pd.DataFrame(
        {"group": groups.to_numpy(), "actual": y, "prediction": prediction, "probability": probability}
    )
    rows: list[dict[str, float | int | str]] = []
    for group, data in working.groupby("group", sort=True, observed=True):
        actual = data["actual"].to_numpy()
        predicted = data["prediction"].to_numpy()
        tp = int(((actual == 1) & (predicted == 1)).sum())
        tn = int(((actual == 0) & (predicted == 0)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())
        actual_rate = float(actual.mean())
        average_probability = float(data["probability"].mean())
        calibration_gap = average_probability - actual_rate
        rows.append(
            {
                "group": str(group),
                "sample_size": len(data),
                "actual_churn_rate": actual_rate,
                "predicted_churn_rate": float(predicted.mean()),
                "precision": _safe_rate(tp, tp + fp),
                "recall": _safe_rate(tp, tp + fn),
                "false_positive_rate": _safe_rate(fp, fp + tn),
                "false_negative_rate": _safe_rate(fn, fn + tp),
                "average_predicted_probability": average_probability,
                "calibration_gap": calibration_gap,
                "absolute_calibration_gap": abs(calibration_gap),
                "true_positive": tp,
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn,
            }
        )
    return pd.DataFrame(rows)


def _range_of_valid(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.max() - values.min()) if len(values) >= 2 else float("nan")


def calculate_disparities(
    metrics: pd.DataFrame,
    *,
    thresholds: dict[str, float] | None = None,
) -> tuple[DisparityResult, ...]:
    """Calculate max-min screening gaps without assigning a fairness verdict."""

    configured = {**DEFAULT_DISPARITY_THRESHOLDS, **(thresholds or {})}
    definitions = [
        ("demographic_parity_difference", "Demographic parity difference", "predicted_churn_rate"),
        ("equal_opportunity_difference", "Equal opportunity difference", "recall"),
        ("false_positive_rate_difference", "False positive rate difference", "false_positive_rate"),
        ("calibration_difference", "Calibration difference", "calibration_gap"),
    ]
    results: list[DisparityResult] = []
    for metric, display_name, column in definitions:
        value = _range_of_valid(metrics[column])
        threshold = configured[metric]
        results.append(
            DisparityResult(
                metric=metric,
                display_name=display_name,
                value=value,
                review_threshold=threshold,
                flagged=bool(np.isfinite(value) and value >= threshold),
                explanation=METRIC_EXPLANATIONS[metric],
            )
        )
    return tuple(results)


def generate_audit_warnings(
    metrics: pd.DataFrame,
    *,
    min_group_size: int = 100,
    external_drift: bool = False,
) -> tuple[AuditWarning, ...]:
    warnings: list[AuditWarning] = []
    small = metrics.loc[metrics["sample_size"] < min_group_size, "group"].astype(str).tolist()
    if small:
        warnings.append(
            AuditWarning(
                "warning",
                "small_groups",
                f"Groups below the {min_group_size}-row review minimum: {', '.join(small)}. "
                "Their rates may be unstable.",
            )
        )
    undefined_columns = [
        column
        for column in ("precision", "recall", "false_positive_rate", "false_negative_rate")
        if metrics[column].isna().any()
    ]
    if undefined_columns:
        warnings.append(
            AuditWarning(
                "warning",
                "undefined_rates",
                "Some error rates are undefined because at least one group lacks the necessary "
                "actual or predicted class: " + ", ".join(undefined_columns) + ".",
            )
        )
    poorly_calibrated = metrics.loc[metrics["absolute_calibration_gap"] >= 0.10, "group"].astype(str).tolist()
    if poorly_calibrated:
        warnings.append(
            AuditWarning(
                "warning",
                "group_calibration",
                "Average predicted probabilities differ from observed churn by at least 10 points "
                "for: " + ", ".join(poorly_calibrated) + ".",
            )
        )
    if external_drift:
        warnings.append(
            AuditWarning(
                "warning",
                "external_drift",
                "The external benchmark is materially drifted. Group gaps may "
                "reflect dataset construction or distribution shift rather than durable behavior.",
            )
        )
    return tuple(warnings)


def audit_attribute(
    attribute: str,
    display_name: str,
    attribute_kind: AttributeKind,
    group_values: pd.Series,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
    min_group_size: int = 100,
    external_drift: bool = False,
) -> GroupAudit:
    metrics = calculate_group_metrics(
        group_values, y_true, probabilities, threshold=threshold
    )
    return GroupAudit(
        attribute=attribute,
        display_name=display_name,
        attribute_kind=attribute_kind,
        metrics=metrics,
        disparities=calculate_disparities(metrics),
        warnings=generate_audit_warnings(
            metrics, min_group_size=min_group_size, external_drift=external_drift
        ),
    )


def responsible_ai_review_summary(
    protected_audits: list[GroupAudit],
    business_audits: list[GroupAudit],
    *,
    external_drift: bool,
    external_calibration_warning: bool = False,
) -> tuple[str, ...]:
    protected_flags = sum(result.flagged for audit in protected_audits for result in audit.disparities)
    business_flags = sum(result.flagged for audit in business_audits for result in audit.disparities)
    summary = [
        f"Protected-attribute screening identified {protected_flags} metric gap(s) above the configured "
        "review thresholds. These are possible disparities requiring context and investigation, not "
        "a conclusion that the model is fair or unfair.",
        f"Business-segment analysis identified {business_flags} metric gap(s) above the same screening "
        "thresholds. Subscription Type and Contract Length are commercial segments; their results "
        "describe performance consistency and operational risk, not protected-attribute fairness.",
        "Age and Gender remain audit-only and were not used as model inputs. Proxy relationships may "
        "still produce different outcomes across these groups.",
    ]
    if external_drift:
        summary.append(
            "Because the external benchmark is drifted, its group-level "
            "findings should be treated as exploratory and validated on representative real-world data."
        )
    if external_calibration_warning:
        summary.append(
            "External probabilities are poorly calibrated, so probability levels and calibration "
            "gaps should not be interpreted as validated real-world risk estimates."
        )
    return tuple(summary)
