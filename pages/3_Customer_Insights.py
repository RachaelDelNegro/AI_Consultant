"""InsightFlow Milestone 3: global and customer-level model explanations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.insightflow.evaluation import evaluate_probabilities
from src.insightflow.explainability import (
    build_explanation_engine,
    explain_customer,
    explanation_stability_notes,
    global_feature_importance,
)


st.set_page_config(page_title="InsightFlow · Customer Insights", page_icon="◈", layout="wide")


def select_customer(frame: pd.DataFrame, id_column: str | None) -> pd.DataFrame | None:
    """Select one row without placing hundreds of thousands of IDs in the browser."""

    if id_column and id_column in frame:
        mode = st.radio("Customer selection", ["Customer ID", "Row number"], horizontal=True)
    else:
        mode = "Row number"

    if mode == "Customer ID":
        default_id = str(frame.iloc[0][id_column])
        requested = st.text_input("Customer ID", value=default_id)
        matches = frame.loc[frame[id_column].astype(str) == requested]
        if matches.empty:
            st.warning("No exact customer ID match was found in the selected dataset.")
            return None
        return matches.iloc[[0]]

    row_number = st.number_input(
        "Row number",
        min_value=0,
        max_value=max(len(frame) - 1, 0),
        value=0,
        step=1,
    )
    return frame.iloc[[int(row_number)]]


st.title("Customer Insights")
st.caption("Milestone 3 · Model drivers, SHAP contributions, and explanation stability")
st.warning(
    "These explanations describe associations learned by the model. They do not show that a feature "
    "caused churn or that changing it would change the outcome."
)

context = st.session_state.get("insightflow_data_context")
comparison = st.session_state.get("insightflow_model_comparison")
model_signature = st.session_state.get("insightflow_model_signature")
if context is None:
    st.info("Load and validate data on the Data Foundation page first.")
    st.stop()
if comparison is None or model_signature is None:
    st.info("Run the three-fold comparison on the Model Performance page before generating explanations.")
    st.stop()

train = context["train"]
test = context["test"]
schema = context["schema"]

artifact_signature = st.session_state.get("insightflow_explanation_signature")
if artifact_signature != model_signature:
    with st.spinner("Preparing model-specific SHAP explainers and global driver summaries…"):
        engines = {
            key: build_explanation_engine(
                key,
                result.display_name,
                result.fitted_pipeline,
                train,
                schema,
            )
            for key, result in comparison.models.items()
        }
        global_importances = {
            key: global_feature_importance(engine, train, schema)
            for key, engine in engines.items()
        }
        st.session_state["insightflow_explanation_engines"] = engines
        st.session_state["insightflow_global_importances"] = global_importances
        st.session_state["insightflow_explanation_signature"] = model_signature

engines = st.session_state["insightflow_explanation_engines"]
global_importances = st.session_state["insightflow_global_importances"]

st.header("Global model drivers")
global_columns = st.columns(2)
for column, key in zip(global_columns, ["baseline", "challenger"]):
    with column:
        engine = engines[key]
        importance = global_importances[key]
        st.subheader(engine.model_name)
        chart = importance.set_index("display_name")[["mean_absolute_shap"]].sort_values(
            "mean_absolute_shap"
        )
        st.bar_chart(chart, horizontal=True)
        st.dataframe(
            importance[["rank", "display_name", "importance_share"]].style.format(
                {"importance_share": "{:.1%}"}
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(engine.method)

st.header("Customer-level explanation")
source_options = ["External benchmark", "Training data"] if test is not None else ["Training data"]
source = st.selectbox("Customer dataset", source_options)
customer_frame = test if source == "External benchmark" else train
customer = select_customer(customer_frame, schema.id_column)
if customer is None:
    st.stop()

model_key = st.selectbox(
    "Explanation model",
    list(comparison.models),
    format_func=lambda key: comparison.models[key].display_name,
)
comparison_key = "challenger" if model_key == "baseline" else "baseline"

explanations = {
    key: explain_customer(engine, customer, schema, top_n=5)
    for key, engine in engines.items()
}
selected = explanations[model_key]
other = explanations[comparison_key]

summary_columns = st.columns(3)
customer_label = (
    str(customer.iloc[0][schema.id_column]) if schema.id_column else str(customer.index[0])
)
summary_columns[0].metric("Customer", customer_label)
summary_columns[1].metric("Predicted churn probability", f"{selected.probability:.1%}")
summary_columns[2].metric("Model", selected.model_name)

if source == "External benchmark" and comparison.external_target is not None:
    model_result = comparison.models[model_key]
    external_metrics = evaluate_probabilities(
        comparison.external_target, model_result.external_probabilities
    ).metrics
    if external_metrics.expected_calibration_error > 0.05:
        st.error(
            f"Probability caution: this model's external calibration error is "
            f"{external_metrics.expected_calibration_error:.3f}. Treat {selected.probability:.1%} "
            "as an unreliable score, not a validated real-world probability."
        )

drivers = pd.DataFrame(
    [
        {
            "Driver": item.display_name,
            "Customer value": "missing" if pd.isna(item.customer_value) else str(item.customer_value),
            "Direction": "Upward signal" if item.contribution >= 0 else "Downward signal",
            "SHAP contribution": item.contribution,
        }
        for item in selected.contributions
    ]
)
st.subheader("Top model drivers")
st.bar_chart(
    drivers.set_index("Driver")[["SHAP contribution"]].sort_values("SHAP contribution"),
    horizontal=True,
)
st.dataframe(
    drivers.style.format({"SHAP contribution": "{:+.3f}"}),
    hide_index=True,
    width="stretch",
)
st.caption(
    "Positive SHAP values push the model score upward; negative values push it downward. "
    "Values are in the model's raw additive output space, not probability points."
)

st.subheader("Business interpretation")
for statement in selected.plain_english:
    st.markdown(f"- {statement}")
st.info(
    f"Overall, the {selected.model_name} combined these signals into a {selected.probability:.1%} "
    "churn score. This is a description of the fitted model's reasoning, not a causal diagnosis."
)

st.subheader("Explanation stability")
notes = explanation_stability_notes(
    selected,
    other,
    global_importances[model_key],
    global_importances[comparison_key],
    external_customer=source == "External benchmark",
)
for note in notes:
    st.markdown(f"- {note}")

with st.expander("Method and safeguards"):
    st.markdown(
        "- Logistic regression uses SHAP LinearExplainer with a deterministic training-data background sample.\n"
        "- Histogram gradient boosting uses TreeExplainer in the model's raw output space.\n"
        "- One-hot encoded contributions are summed back to their original business feature.\n"
        "- Global importance is mean absolute SHAP magnitude on a deterministic training sample.\n"
        "- Age, Gender, and Customer ID are not included in either model or explanation.\n"
        "- Cross-model overlap is a sensitivity indicator, not proof that an explanation is correct."
    )
