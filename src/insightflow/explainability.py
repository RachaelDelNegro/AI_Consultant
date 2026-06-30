"""SHAP-based global and customer-level model explanations."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# SHAP imports Matplotlib even though InsightFlow renders with Streamlit charts.
# Keep that optional cache in a writable location for local and CI environments.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/insightflow-matplotlib")
import shap  # noqa: E402

from .schema import SchemaMapping


@dataclass(frozen=True)
class FeatureContribution:
    feature: str
    display_name: str
    customer_value: Any
    contribution: float
    direction: str


@dataclass(frozen=True)
class CustomerExplanation:
    model_key: str
    model_name: str
    probability: float
    base_value: float
    method: str
    contributions: tuple[FeatureContribution, ...]
    plain_english: tuple[str, ...]


@dataclass
class ExplanationEngine:
    model_key: str
    model_name: str
    pipeline: Any
    explainer: Any
    encoded_feature_names: tuple[str, ...]
    source_feature_names: tuple[str, ...]
    method: str

    def shap_values(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        transformed = self.pipeline.named_steps["preprocessor"].transform(frame)
        explanation = self.explainer(transformed)
        values = np.asarray(explanation.values, dtype=float)
        if values.ndim == 3 and values.shape[-1] == 2:
            values = values[:, :, 1]
        if values.ndim == 1:
            values = values.reshape(1, -1)
        base_values = np.asarray(explanation.base_values, dtype=float)
        if base_values.ndim == 0:
            base_values = np.repeat(float(base_values), len(frame))
        elif base_values.ndim > 1:
            base_values = base_values[:, -1]
        return values, base_values.reshape(-1)


def display_feature_name(feature: str) -> str:
    return feature.replace("_", " ").title()


def _encoded_to_source_names(preprocessor: Any, schema: SchemaMapping) -> tuple[str, ...]:
    source_names: list[str] = []
    if schema.numeric_features:
        numeric_slice = preprocessor.output_indices_["numeric"]
        source_names.extend(schema.numeric_features)
        if numeric_slice.stop - numeric_slice.start != len(schema.numeric_features):
            raise ValueError("Numeric preprocessing output no longer matches the schema.")

    if schema.categorical_features:
        categorical_pipeline = preprocessor.named_transformers_["categorical"]
        encoder = categorical_pipeline.named_steps["encoder"]
        categorical_slice = preprocessor.output_indices_["categorical"]
        for feature, categories in zip(schema.categorical_features, encoder.categories_):
            source_names.extend([feature] * len(categories))
        if categorical_slice.stop - categorical_slice.start != len(source_names) - len(
            schema.numeric_features
        ):
            raise ValueError("Categorical preprocessing output no longer matches the schema.")

    encoded_names = preprocessor.get_feature_names_out()
    if len(source_names) != len(encoded_names):
        raise ValueError("Unable to map encoded model inputs back to source features.")
    return tuple(source_names)


def build_explanation_engine(
    model_key: str,
    model_name: str,
    pipeline: Any,
    background: pd.DataFrame,
    schema: SchemaMapping,
    *,
    background_size: int = 200,
    random_state: int = 42,
) -> ExplanationEngine:
    """Build the safest model-specific SHAP explainer for a fitted pipeline."""

    if background.empty:
        raise ValueError("A non-empty background dataset is required for explanations.")
    sampled = background.loc[:, list(schema.features)]
    if len(sampled) > background_size:
        sampled = sampled.sample(background_size, random_state=random_state)

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    transformed_background = preprocessor.transform(sampled)
    encoded_names = tuple(map(str, preprocessor.get_feature_names_out()))
    source_names = _encoded_to_source_names(preprocessor, schema)

    if model_key == "baseline":
        explainer = shap.LinearExplainer(model, transformed_background)
        method = "SHAP LinearExplainer on log-odds"
    elif model_key == "challenger":
        explainer = shap.TreeExplainer(
            model,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )
        method = "SHAP TreeExplainer on raw model output"
    else:
        raise ValueError(f"Unsupported model key for explanation: {model_key}")

    return ExplanationEngine(
        model_key=model_key,
        model_name=model_name,
        pipeline=pipeline,
        explainer=explainer,
        encoded_feature_names=encoded_names,
        source_feature_names=source_names,
        method=method,
    )


def _aggregate_contributions(
    values: np.ndarray,
    source_names: tuple[str, ...],
    schema: SchemaMapping,
) -> np.ndarray:
    aggregated = np.zeros((values.shape[0], len(schema.features)), dtype=float)
    feature_positions = {feature: index for index, feature in enumerate(schema.features)}
    for encoded_index, source_feature in enumerate(source_names):
        aggregated[:, feature_positions[source_feature]] += values[:, encoded_index]
    return aggregated


def global_feature_importance(
    engine: ExplanationEngine,
    frame: pd.DataFrame,
    schema: SchemaMapping,
    *,
    sample_size: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Return mean absolute SHAP importance aggregated to source columns."""

    sample = frame.loc[:, list(schema.features)]
    if len(sample) > sample_size:
        sample = sample.sample(sample_size, random_state=random_state)
    values, _ = engine.shap_values(sample)
    aggregated = _aggregate_contributions(values, engine.source_feature_names, schema)
    importance = np.mean(np.abs(aggregated), axis=0)
    total = float(importance.sum())
    result = pd.DataFrame(
        {
            "feature": schema.features,
            "display_name": [display_feature_name(feature) for feature in schema.features],
            "mean_absolute_shap": importance,
            "importance_share": importance / total if total else np.zeros_like(importance),
        }
    ).sort_values("mean_absolute_shap", ascending=False, ignore_index=True)
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    result["method"] = engine.method
    return result


def plain_english_driver(contribution: FeatureContribution) -> str:
    """Describe a contribution without causal or prescriptive language."""

    value = "missing" if pd.isna(contribution.customer_value) else str(contribution.customer_value)
    if contribution.direction == "increases":
        return (
            f"{contribution.display_name} ({value}) was an upward churn-risk signal in this "
            "model prediction relative to its reference pattern."
        )
    return (
        f"{contribution.display_name} ({value}) was a downward churn-risk signal in this "
        "model prediction relative to its reference pattern."
    )


def explain_customer(
    engine: ExplanationEngine,
    customer: pd.DataFrame,
    schema: SchemaMapping,
    *,
    top_n: int = 5,
) -> CustomerExplanation:
    """Explain one customer prediction with signed, source-level SHAP drivers."""

    if len(customer) != 1:
        raise ValueError("Customer explanations require exactly one row.")
    feature_frame = customer.loc[:, list(schema.features)]
    values, base_values = engine.shap_values(feature_frame)
    aggregated = _aggregate_contributions(values, engine.source_feature_names, schema)[0]
    probability = float(engine.pipeline.predict_proba(feature_frame)[0, 1])

    contributions = [
        FeatureContribution(
            feature=feature,
            display_name=display_feature_name(feature),
            customer_value=customer.iloc[0][feature],
            contribution=float(value),
            direction="increases" if value >= 0 else "decreases",
        )
        for feature, value in zip(schema.features, aggregated)
    ]
    contributions.sort(key=lambda item: abs(item.contribution), reverse=True)
    selected = tuple(contributions[: min(top_n, len(contributions))])
    return CustomerExplanation(
        model_key=engine.model_key,
        model_name=engine.model_name,
        probability=probability,
        base_value=float(base_values[0]),
        method=engine.method,
        contributions=selected,
        plain_english=tuple(plain_english_driver(item) for item in selected),
    )


def explanation_stability_notes(
    selected: CustomerExplanation,
    comparison: CustomerExplanation,
    selected_global: pd.DataFrame,
    comparison_global: pd.DataFrame,
    *,
    external_customer: bool,
) -> tuple[str, ...]:
    """Summarize cross-model rank agreement and known reliability constraints."""

    selected_local = {item.feature for item in selected.contributions[:3]}
    comparison_local = {item.feature for item in comparison.contributions[:3]}
    local_overlap = len(selected_local & comparison_local)
    selected_top_global = set(selected_global.head(5)["feature"])
    comparison_top_global = set(comparison_global.head(5)["feature"])
    global_overlap = len(selected_top_global & comparison_top_global)

    notes = [
        f"The two models share {local_overlap} of this customer's top 3 drivers and "
        f"{global_overlap} of their top 5 global drivers."
    ]
    if local_overlap <= 1:
        notes.append(
            "The local driver ranking is model-sensitive; treat individual factor ordering as unstable."
        )
    else:
        notes.append(
            "Some leading signals agree across models, but agreement does not establish causality."
        )
    if external_customer:
        notes.append(
            "This customer comes from the drifted external benchmark, where both models showed poor calibration."
        )
    notes.append(
        "SHAP values explain the fitted model's associations, not what would happen if a customer attribute changed."
    )
    return tuple(notes)
