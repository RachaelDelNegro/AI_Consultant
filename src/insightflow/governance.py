"""Reliability warnings and lightweight model-card generation."""

from __future__ import annotations

from dataclasses import dataclass

from .drift import DriftResult
from .evaluation import BinaryMetrics
from .schema import SchemaMapping
from .validation import ValidationIssue


@dataclass(frozen=True)
class ReliabilityWarning:
    severity: str
    title: str
    message: str


@dataclass(frozen=True)
class ModelCard:
    model_name: str
    purpose: str
    features_used: tuple[str, ...]
    excluded_features: tuple[str, ...]
    internal_performance: BinaryMetrics
    external_performance: BinaryMetrics | None
    risks: tuple[str, ...]
    limitations: tuple[str, ...]


def assess_reliability(
    internal: BinaryMetrics,
    external: BinaryMetrics | None,
    *,
    drift_results: list[DriftResult] | None = None,
    validation_issues: list[ValidationIssue] | None = None,
) -> list[ReliabilityWarning]:
    warnings: list[ReliabilityWarning] = []
    drifted = [item.feature for item in (drift_results or []) if item.warning]
    if drifted:
        warnings.append(
            ReliabilityWarning(
                "warning",
                "Population drift detected",
                "The external data differs materially for: " + ", ".join(drifted) + ".",
            )
        )

    synthetic_rules = [
        issue.message
        for issue in (validation_issues or [])
        if issue.code in {"near_deterministic_category", "near_perfect_target_correlation"}
    ]
    if synthetic_rules:
        warnings.append(
            ReliabilityWarning(
                "warning",
                "Near-deterministic training behavior",
                "Training patterns may reflect synthetic rules or leakage rather than durable behavior.",
            )
        )

    if external is not None:
        auc_gap = internal.roc_auc - external.roc_auc
        if auc_gap > 0.10:
            warnings.append(
                ReliabilityWarning(
                    "error",
                    "Severe generalization gap",
                    f"ROC-AUC falls by {auc_gap:.3f} from internal validation to the external benchmark.",
                )
            )
        if external.predicted_positive_rate > 0.90 or external.predicted_positive_rate < 0.10:
            warnings.append(
                ReliabilityWarning(
                    "error",
                    "Prediction collapse",
                    f"At this threshold, {external.predicted_positive_rate:.1%} of external rows are predicted positive.",
                )
            )
        if external.expected_calibration_error > 0.05:
            warnings.append(
                ReliabilityWarning(
                    "warning",
                    "External probabilities are poorly calibrated",
                    f"External expected calibration error is {external.expected_calibration_error:.3f}.",
                )
            )
    return warnings


def build_model_card(
    model_name: str,
    schema: SchemaMapping,
    internal: BinaryMetrics,
    external: BinaryMetrics | None,
    reliability_warnings: list[ReliabilityWarning],
) -> ModelCard:
    excluded = tuple(
        column
        for column in ((schema.id_column,) if schema.id_column else ()) + schema.protected_attributes
    )
    risks = tuple(warning.message for warning in reliability_warnings)
    limitations = (
        "The dataset appears synthetic or rule-generated and may not represent real customer behavior.",
        "The external benchmark has material population and target-rate drift.",
        "Total Spend, Support Calls, Payment Delay, and Last Interaction are assumed to be available at prediction time; their measurement windows remain unverified.",
        "Predictions estimate association, not the causal effect of any retention action.",
        "Age and Gender are audit-only by policy and are not model inputs.",
    )
    return ModelCard(
        model_name=model_name,
        purpose="Estimate customer churn risk for prioritization and analytical decision support.",
        features_used=schema.features,
        excluded_features=excluded,
        internal_performance=internal,
        external_performance=external,
        risks=risks,
        limitations=limitations,
    )
