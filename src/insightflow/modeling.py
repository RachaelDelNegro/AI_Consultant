"""Model construction, out-of-fold validation, and external evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .evaluation import BinaryMetrics, encode_binary_target, evaluate_probabilities
from .preprocessing import build_preprocessor
from .schema import SchemaMapping


@dataclass
class ModelResult:
    key: str
    display_name: str
    fitted_pipeline: Pipeline
    out_of_fold_probabilities: np.ndarray
    fold_metrics: tuple[BinaryMetrics, ...]
    external_probabilities: np.ndarray | None = None


@dataclass
class ModelComparison:
    models: dict[str, ModelResult]
    internal_target: np.ndarray
    external_target: np.ndarray | None
    folds: int


def build_model_pipelines(
    schema: SchemaMapping,
    *,
    random_state: int = 42,
    challenger_max_iter: int = 120,
) -> dict[str, tuple[str, Pipeline]]:
    """Build the regularized baseline and nonlinear challenger."""

    baseline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(schema)),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    challenger = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(schema)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.08,
                    max_iter=challenger_max_iter,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )
    return {
        "baseline": ("Logistic regression baseline", baseline),
        "challenger": ("Histogram gradient boosting challenger", challenger),
    }


def _cross_validated_probabilities(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: np.ndarray,
    *,
    folds: int,
    random_state: int,
) -> tuple[np.ndarray, tuple[BinaryMetrics, ...]]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    probabilities = np.zeros(len(target), dtype=float)
    fold_metrics: list[BinaryMetrics] = []
    for train_index, validation_index in splitter.split(features, target):
        fold_pipeline = clone(pipeline)
        fold_pipeline.fit(features.iloc[train_index], target[train_index])
        fold_probability = fold_pipeline.predict_proba(features.iloc[validation_index])[:, 1]
        probabilities[validation_index] = fold_probability
        fold_metrics.append(
            evaluate_probabilities(target[validation_index], fold_probability).metrics
        )
    return probabilities, tuple(fold_metrics)


def fit_model_comparison(
    train: pd.DataFrame,
    schema: SchemaMapping,
    *,
    external: pd.DataFrame | None = None,
    folds: int = 3,
    random_state: int = 42,
    challenger_max_iter: int = 120,
) -> ModelComparison:
    """Validate both models internally, then refit for external evaluation."""

    if folds < 2:
        raise ValueError("Cross-validation requires at least two folds.")
    labeled_train = train.loc[train[schema.target].notna()].reset_index(drop=True)
    y_train = encode_binary_target(labeled_train[schema.target], schema.positive_target)
    if np.bincount(y_train).min() < folds:
        raise ValueError("Each target class must contain at least one row per cross-validation fold.")
    x_train = labeled_train.loc[:, list(schema.features)]

    external_target: np.ndarray | None = None
    external_features: pd.DataFrame | None = None
    if external is not None:
        external_features = external.loc[:, list(schema.features)]
        if schema.target in external:
            labeled_mask = external[schema.target].notna()
            if not bool(labeled_mask.all()):
                external_features = external_features.loc[labeled_mask].reset_index(drop=True)
            external_target = encode_binary_target(
                external.loc[labeled_mask, schema.target].reset_index(drop=True),
                schema.positive_target,
            )

    results: dict[str, ModelResult] = {}
    for key, (display_name, pipeline) in build_model_pipelines(
        schema,
        random_state=random_state,
        challenger_max_iter=challenger_max_iter,
    ).items():
        oof_probability, fold_metrics = _cross_validated_probabilities(
            pipeline,
            x_train,
            y_train,
            folds=folds,
            random_state=random_state,
        )
        fitted = clone(pipeline).fit(x_train, y_train)
        external_probability = (
            fitted.predict_proba(external_features)[:, 1]
            if external_features is not None
            else None
        )
        results[key] = ModelResult(
            key=key,
            display_name=display_name,
            fitted_pipeline=fitted,
            out_of_fold_probabilities=oof_probability,
            fold_metrics=fold_metrics,
            external_probabilities=external_probability,
        )

    return ModelComparison(
        models=results,
        internal_target=y_train,
        external_target=external_target,
        folds=folds,
    )
