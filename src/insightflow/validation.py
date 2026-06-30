"""Dataset-quality and leakage-risk checks for InsightFlow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .data_cleaning import CleaningResult
from .schema import SchemaMapping

Severity = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class ValidationIssue:
    severity: Severity
    code: str
    message: str
    column: str | None = None


@dataclass
class ValidationReport:
    issues: list[ValidationIssue]

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def _add_missingness_issues(
    issues: list[ValidationIssue], data: pd.DataFrame, columns: tuple[str, ...]
) -> None:
    for column in columns:
        if column not in data:
            continue
        count = int(data[column].isna().sum())
        if count:
            rate = count / max(len(data), 1)
            severity: Severity = "error" if rate == 1 else "warning"
            issues.append(
                ValidationIssue(
                    severity,
                    "missing_values",
                    f"{column} has {count:,} missing values ({rate:.1%}).",
                    column,
                )
            )


def validate_dataset(
    cleaning: CleaningResult,
    schema: SchemaMapping,
    *,
    require_target: bool = True,
) -> ValidationReport:
    """Validate cleaned data without mutating it."""

    data = cleaning.data
    issues: list[ValidationIssue] = []

    for message in schema.role_errors(data.columns if require_target else set(data.columns) | {schema.target}):
        issues.append(ValidationIssue("error", "invalid_schema", message))

    columns_to_check = tuple(
        column
        for column in schema.mapped_columns
        if column in data and (require_target or column != schema.target)
    )
    _add_missingness_issues(issues, data, columns_to_check)

    if cleaning.blank_rows_removed:
        issues.append(
            ValidationIssue(
                "info",
                "blank_rows_removed",
                f"Removed {cleaning.blank_rows_removed:,} entirely blank rows.",
            )
        )

    for column, count in cleaning.numeric_coercion_failures.items():
        issues.append(
            ValidationIssue(
                "warning",
                "numeric_coercion",
                f"{count:,} values in {column} could not be parsed as numbers and will be imputed.",
                column,
            )
        )

    if schema.id_column and schema.id_column in data:
        duplicate_count = int(data[schema.id_column].duplicated(keep=False).sum())
        if duplicate_count:
            issues.append(
                ValidationIssue(
                    "error",
                    "duplicate_ids",
                    f"{duplicate_count:,} rows have duplicated {schema.id_column} values.",
                    schema.id_column,
                )
            )
        missing_ids = int(data[schema.id_column].isna().sum())
        if missing_ids:
            issues.append(
                ValidationIssue(
                    "error",
                    "missing_ids",
                    f"{missing_ids:,} rows are missing {schema.id_column}; reporting requires stable IDs.",
                    schema.id_column,
                )
            )

    if require_target and schema.target in data:
        target = data[schema.target].dropna()
        values = list(pd.unique(target))
        if len(values) != 2:
            issues.append(
                ValidationIssue(
                    "error",
                    "non_binary_target",
                    f"{schema.target} must contain exactly two non-null classes; found {len(values)}.",
                    schema.target,
                )
            )
        elif schema.positive_target not in values and str(schema.positive_target) not in {str(v) for v in values}:
            issues.append(
                ValidationIssue(
                    "error",
                    "unknown_positive_target",
                    f"Positive class {schema.positive_target!r} is not present in {schema.target}.",
                    schema.target,
                )
            )
        else:
            class_rates = target.value_counts(normalize=True)
            minority_rate = float(class_rates.min())
            if minority_rate < 0.05:
                severity: Severity = "error"
            elif minority_rate < 0.20:
                severity = "warning"
            else:
                severity = "info"
            issues.append(
                ValidationIssue(
                    severity,
                    "target_balance",
                    f"Minority target class represents {minority_rate:.1%} of labeled rows.",
                    schema.target,
                )
            )

    for column in schema.numeric_features:
        if column in data and not pd.api.types.is_numeric_dtype(data[column]):
            issues.append(
                ValidationIssue("error", "invalid_numeric_type", f"{column} is not numeric.", column)
            )

    for column in schema.features:
        if column not in data:
            continue
        non_null = data[column].dropna()
        uniqueness = non_null.nunique(dropna=True) / max(len(non_null), 1)
        if uniqueness > 0.98:
            issues.append(
                ValidationIssue(
                    "warning",
                    "identifier_like_feature",
                    f"{column} is {uniqueness:.1%} unique and may be an identifier rather than a predictor.",
                    column,
                )
            )

        if require_target and schema.target in data and data[column].equals(data[schema.target]):
            issues.append(
                ValidationIssue(
                    "error",
                    "target_copy",
                    f"{column} exactly duplicates the target and is direct leakage.",
                    column,
                )
            )

    risky_terms = ("churn", "cancel", "closed", "termination", "target", "label", "outcome")
    for column in schema.features:
        if any(term in column.lower() for term in risky_terms):
            issues.append(
                ValidationIssue(
                    "warning",
                    "suspicious_feature_name",
                    f"{column} may encode an outcome; confirm it is known at prediction time.",
                    column,
                )
            )

    if require_target and schema.target in data:
        encoded_target = (data[schema.target].astype(str) == str(schema.positive_target)).astype(float)
        for column in schema.numeric_features:
            if column not in data:
                continue
            correlation = data[column].corr(encoded_target)
            if pd.notna(correlation) and abs(float(correlation)) > 0.95:
                issues.append(
                    ValidationIssue(
                        "warning",
                        "near_perfect_target_correlation",
                        f"{column} has {correlation:.3f} correlation with the target; investigate leakage.",
                        column,
                    )
                )

        for column in schema.categorical_features:
            if column not in data:
                continue
            grouped = (
                pd.DataFrame({"feature": data[column], "target": encoded_target})
                .dropna(subset=["feature"])
                .groupby("feature", observed=True)["target"]
                .agg(["size", "mean"])
            )
            suspicious = grouped[(grouped["size"] >= 30) & ((grouped["mean"] <= 0.01) | (grouped["mean"] >= 0.99))]
            if not suspicious.empty:
                levels = ", ".join(map(str, suspicious.index[:5]))
                issues.append(
                    ValidationIssue(
                        "warning",
                        "near_deterministic_category",
                        f"{column} contains levels with near-deterministic target outcomes ({levels}); "
                        "confirm this is not leakage or a data-generation artifact.",
                        column,
                    )
                )

    if not issues:
        issues.append(ValidationIssue("info", "checks_passed", "No validation issues detected."))
    return ValidationReport(issues)
