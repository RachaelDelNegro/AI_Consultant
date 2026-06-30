"""InsightFlow Milestone 2: model comparison and reliability diagnostics."""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from src.insightflow.drift import calculate_drift
from src.insightflow.evaluation import BinaryMetrics, evaluate_probabilities, select_cost_sensitive_threshold
from src.insightflow.governance import assess_reliability, build_model_card
from src.insightflow.modeling import ModelComparison, fit_model_comparison


st.set_page_config(page_title="InsightFlow · Model Performance", page_icon="◈", layout="wide")


@st.cache_resource(show_spinner=False)
def train_models(train: pd.DataFrame, test: pd.DataFrame | None, schema: object) -> ModelComparison:
    return fit_model_comparison(train, schema, external=test, folds=3)


def context_signature(train: pd.DataFrame, test: pd.DataFrame | None, schema: object) -> str:
    digest = hashlib.sha1(repr(schema).encode())
    for frame in (train, test):
        if frame is None:
            digest.update(b"<no-frame>")
            continue
        mapped = [column for column in schema.mapped_columns if column in frame]
        row_hashes = pd.util.hash_pandas_object(frame.loc[:, mapped], index=True)
        digest.update(row_hashes.to_numpy().tobytes())
    return digest.hexdigest()


def metrics_record(model_name: str, scope: str, metrics: BinaryMetrics) -> dict[str, object]:
    return {
        "Model": model_name,
        "Evaluation": scope,
        "Accuracy": metrics.accuracy,
        "Precision": metrics.precision,
        "Recall": metrics.recall,
        "F1": metrics.f1,
        "ROC-AUC": metrics.roc_auc,
        "Brier score ↓": metrics.brier_score,
        "Calibration error ↓": metrics.expected_calibration_error,
        "Predicted churn rate": metrics.predicted_positive_rate,
    }


def show_confusion_matrix(metrics: BinaryMetrics) -> None:
    frame = pd.DataFrame(
        metrics.confusion_matrix,
        index=["Actual retain", "Actual churn"],
        columns=["Predicted retain", "Predicted churn"],
    )
    st.dataframe(frame, width="stretch")


def show_calibration(result: object, title: str) -> None:
    points = pd.DataFrame(
        [
            {
                "Mean predicted probability": point.mean_predicted_probability,
                "Observed churn rate": point.observed_rate,
                "Perfect calibration": point.mean_predicted_probability,
            }
            for point in result.calibration_points
        ]
    )
    st.markdown(f"**{title}**")
    if points.empty:
        st.info("Not enough probability variation to draw a calibration curve.")
    else:
        st.line_chart(
            points,
            x="Mean predicted probability",
            y=["Observed churn rate", "Perfect calibration"],
        )


st.title("Model Performance")
st.caption("Milestone 2 · Baseline, challenger, validation, calibration, and operating thresholds")

context = st.session_state.get("insightflow_data_context")
if context is None:
    st.warning(
        "Open the Data Foundation page, load the datasets, and approve the schema before modeling."
    )
    st.stop()

train = context["train"]
test = context["test"]
schema = context["schema"]
train_report = context["train_report"]
test_report = context["test_report"]

blocking_errors = list(train_report.errors)
if test_report:
    blocking_errors.extend(test_report.errors)
if blocking_errors:
    st.error("Modeling is blocked because the data contract has validation errors.")
    for issue in blocking_errors:
        st.error(issue.message)
    st.stop()

st.info(
    f"Models use {len(schema.features)} features. The ID and protected attributes "
    f"({', '.join(schema.protected_attributes) or 'none'}) are excluded."
)

signature = context_signature(train, test, schema)
run_requested = st.button("Run 3-fold model comparison", type="primary")
if run_requested:
    with st.spinner("Generating out-of-fold predictions and fitting external benchmark models…"):
        st.session_state["insightflow_model_comparison"] = train_models(train, test, schema)
        st.session_state["insightflow_model_signature"] = signature

comparison = st.session_state.get("insightflow_model_comparison")
if comparison is None or st.session_state.get("insightflow_model_signature") != signature:
    st.write(
        "Run the comparison to train the regularized logistic baseline and histogram gradient "
        "boosting challenger. The external test set is not used for fitting or threshold selection."
    )
    st.stop()

drift_results = calculate_drift(train, test, schema) if test is not None else []

st.header("Baseline vs challenger")
comparison_rows: list[dict[str, object]] = []
default_evaluations: dict[str, tuple[object, object | None]] = {}
for key, model_result in comparison.models.items():
    internal = evaluate_probabilities(
        comparison.internal_target, model_result.out_of_fold_probabilities, threshold=0.5
    )
    external = (
        evaluate_probabilities(
            comparison.external_target, model_result.external_probabilities, threshold=0.5
        )
        if comparison.external_target is not None and model_result.external_probabilities is not None
        else None
    )
    default_evaluations[key] = (internal, external)
    comparison_rows.append(
        metrics_record(model_result.display_name, "Internal 3-fold OOF", internal.metrics)
    )
    if external:
        comparison_rows.append(
            metrics_record(model_result.display_name, "External benchmark", external.metrics)
        )

st.dataframe(
    pd.DataFrame(comparison_rows).style.format(
        {
            "Accuracy": "{:.3f}",
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1": "{:.3f}",
            "ROC-AUC": "{:.3f}",
            "Brier score ↓": "{:.3f}",
            "Calibration error ↓": "{:.3f}",
            "Predicted churn rate": "{:.1%}",
        }
    ),
    hide_index=True,
    width="stretch",
)
st.caption(
    "OOF means out-of-fold: every internal probability was produced by a model that did not train "
    "on that row. Brier score and calibration error are better when lower."
)

model_key = st.selectbox(
    "Model to inspect",
    list(comparison.models),
    format_func=lambda key: comparison.models[key].display_name,
)
model_result = comparison.models[model_key]

st.header("Reliability assessment")
default_internal, default_external = default_evaluations[model_key]
default_warnings = assess_reliability(
    default_internal.metrics,
    default_external.metrics if default_external else None,
    drift_results=drift_results,
    validation_issues=train_report.issues,
)
if any(warning.severity == "error" for warning in default_warnings):
    st.error(
        "This model is not reliable enough for deployment. External behavior materially differs "
        "from internal validation."
    )
elif default_warnings:
    st.warning("Reliability concerns require review before operational use.")
else:
    st.success("No configured reliability warning was triggered.")
for warning in default_warnings:
    with st.expander(f"{warning.title}", expanded=warning.severity == "error"):
        st.write(warning.message)

st.header("Threshold tradeoffs")
cost_columns = st.columns(2)
false_positive_cost = cost_columns[0].number_input(
    "Relative cost of a false positive", min_value=0.0, value=1.0, step=0.5
)
false_negative_cost = cost_columns[1].number_input(
    "Relative cost of a false negative", min_value=0.0, value=5.0, step=0.5
)
recommended_threshold, tradeoff_table = select_cost_sensitive_threshold(
    comparison.internal_target,
    model_result.out_of_fold_probabilities,
    false_positive_cost=false_positive_cost,
    false_negative_cost=false_negative_cost,
)
threshold = st.slider(
    "Decision threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.01
)
st.caption(
    f"Validation-only cost-sensitive recommendation: {recommended_threshold:.2f}. "
    "Change the relative costs to reflect business priorities; the external benchmark is never optimized."
)

internal_selected = evaluate_probabilities(
    comparison.internal_target, model_result.out_of_fold_probabilities, threshold=threshold
)
external_selected = (
    evaluate_probabilities(
        comparison.external_target, model_result.external_probabilities, threshold=threshold
    )
    if comparison.external_target is not None and model_result.external_probabilities is not None
    else None
)

st.line_chart(tradeoff_table.set_index("threshold")[["precision", "recall", "f1"]])
st.dataframe(
    tradeoff_table.iloc[::4].style.format(
        {
            "threshold": "{:.2f}",
            "precision": "{:.3f}",
            "recall": "{:.3f}",
            "f1": "{:.3f}",
            "predicted_positive_rate": "{:.1%}",
            "relative_cost": "{:.1f}",
            "cost_per_1000": "{:.1f}",
        }
    ),
    hide_index=True,
    width="stretch",
)

matrix_columns = st.columns(2)
with matrix_columns[0]:
    st.subheader(f"Internal confusion matrix · threshold {threshold:.2f}")
    show_confusion_matrix(internal_selected.metrics)
with matrix_columns[1]:
    st.subheader(f"External confusion matrix · threshold {threshold:.2f}")
    if external_selected:
        show_confusion_matrix(external_selected.metrics)
    else:
        st.info("A labeled external dataset was not supplied.")

st.header("Calibration")
calibration_columns = st.columns(2)
with calibration_columns[0]:
    show_calibration(internal_selected, "Internal out-of-fold")
    st.metric("Internal Brier score", f"{internal_selected.metrics.brier_score:.3f}")
    st.metric(
        "Internal calibration error",
        f"{internal_selected.metrics.expected_calibration_error:.3f}",
    )
with calibration_columns[1]:
    if external_selected:
        show_calibration(external_selected, "External benchmark")
        st.metric("External Brier score", f"{external_selected.metrics.brier_score:.3f}")
        st.metric(
            "External calibration error",
            f"{external_selected.metrics.expected_calibration_error:.3f}",
        )

with st.expander("Cross-validation fold stability"):
    fold_rows = [
        {"Fold": index, **metrics.as_dict()}
        for index, metrics in enumerate(model_result.fold_metrics, start=1)
    ]
    st.dataframe(pd.DataFrame(fold_rows), hide_index=True, width="stretch")

st.header("Lightweight model card")
selected_warnings = assess_reliability(
    internal_selected.metrics,
    external_selected.metrics if external_selected else None,
    drift_results=drift_results,
    validation_issues=train_report.issues,
)
card = build_model_card(
    model_result.display_name,
    schema,
    internal_selected.metrics,
    external_selected.metrics if external_selected else None,
    selected_warnings,
)
st.markdown(f"**Model:** {card.model_name}")
st.markdown(f"**Purpose:** {card.purpose}")
st.markdown(f"**Features used:** {', '.join(card.features_used)}")
st.markdown(f"**Excluded:** {', '.join(card.excluded_features) or 'None'}")
st.markdown(
    f"**Internal performance at threshold {threshold:.2f}:** ROC-AUC "
    f"{card.internal_performance.roc_auc:.3f}, F1 {card.internal_performance.f1:.3f}, "
    f"Brier {card.internal_performance.brier_score:.3f}."
)
if card.external_performance:
    st.markdown(
        f"**External performance at threshold {threshold:.2f}:** ROC-AUC "
        f"{card.external_performance.roc_auc:.3f}, F1 {card.external_performance.f1:.3f}, "
        f"Brier {card.external_performance.brier_score:.3f}."
    )
st.markdown("**Performance basis:** 3-fold out-of-fold validation and an untouched external benchmark.")
st.markdown("**Risks**")
for risk in card.risks or ("No configured risk warning triggered.",):
    st.markdown(f"- {risk}")
st.markdown("**Limitations**")
for limitation in card.limitations:
    st.markdown(f"- {limitation}")
