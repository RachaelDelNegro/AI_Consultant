"""Simple, interpretable train/test drift diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schema import SchemaMapping


@dataclass(frozen=True)
class DriftResult:
    feature: str
    feature_type: str
    score: float
    threshold: float
    warning: bool
    detail: str


def calculate_drift(
    train: pd.DataFrame, test: pd.DataFrame, schema: SchemaMapping
) -> list[DriftResult]:
    """Calculate SMD for numeric and total-variation distance for categories."""

    results: list[DriftResult] = []
    if schema.target in train and schema.target in test:
        train_rate = (train[schema.target].astype(str) == str(schema.positive_target)).mean()
        test_rate = (test[schema.target].astype(str) == str(schema.positive_target)).mean()
        score = abs(float(test_rate - train_rate))
        results.append(
            DriftResult(
                schema.target,
                "target",
                score,
                0.05,
                score >= 0.05,
                f"Absolute positive-class rate difference: {score:.3f}",
            )
        )

    for column in schema.numeric_features:
        if column not in train or column not in test:
            continue
        left = pd.to_numeric(train[column], errors="coerce")
        right = pd.to_numeric(test[column], errors="coerce")
        pooled_sd = np.sqrt((left.var() + right.var()) / 2)
        score = 0.0 if not pooled_sd or pd.isna(pooled_sd) else abs(float(right.mean() - left.mean())) / pooled_sd
        results.append(
            DriftResult(
                column,
                "numeric",
                score,
                0.25,
                score >= 0.25,
                f"Standardized mean difference: {score:.3f}",
            )
        )

    for column in schema.categorical_features:
        if column not in train or column not in test:
            continue
        left = train[column].fillna("<missing>").value_counts(normalize=True)
        right = test[column].fillna("<missing>").value_counts(normalize=True)
        categories = left.index.union(right.index)
        score = float(0.5 * (left.reindex(categories, fill_value=0) - right.reindex(categories, fill_value=0)).abs().sum())
        results.append(
            DriftResult(
                column,
                "categorical",
                score,
                0.10,
                score >= 0.10,
                f"Total-variation distance: {score:.3f}",
            )
        )
    return results
