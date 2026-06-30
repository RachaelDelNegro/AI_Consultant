"""Reusable sklearn preprocessing for future model pipelines."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import SchemaMapping


def build_preprocessor(schema: SchemaMapping) -> ColumnTransformer:
    """Build an unfitted transformer from an explicit schema mapping."""

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if schema.numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, list(schema.numeric_features)))

    if schema.categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, list(schema.categorical_features)))

    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required.")

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)
