"""InsightFlow Milestone 5: transparent retention strategy decision support."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.insightflow.drift import calculate_drift
from src.insightflow.evaluation import evaluate_probabilities
from src.insightflow.explainability import build_explanation_engine, explain_customer
from src.insightflow.strategy import generate_strategy_advice


st.set_page_config(page_title="InsightFlow · AI Strategy Advisor", page_icon="◈", layout="wide")


def select_customer(frame: pd.DataFrame, id_column: str | None) -> pd.DataFrame | None:
    if id_column and id_column in frame:
        mode = st.radio("Customer selection", ["Customer ID", "Row number"], horizontal=True)
    else:
        mode = "Row number"
    if mode == "Customer ID":
        requested = st.text_input("Customer ID", value=str(frame.iloc[0][id_column]))
        matches = frame.loc[frame[id_column].astype(str) == requested]
        if matches.empty:
            st.warning("No exact customer ID match was found in the selected dataset.")
            return None
        return matches.iloc[[0]]
    row_number = st.number_input(
        "Row number", min_value=0, max_value=max(len(frame) - 1, 0), value=0, step=1
    )
    return frame.iloc[[int(row_number)]]


st.title("AI Strategy Advisor")
st.caption("Milestone 5 · Evidence, intervention hypotheses, and ranked retention options")
st.warning(
    "Recommendations are rule-based hypotheses for decision support. They do not establish that an "
    "intervention caused—or will reduce—churn."
)

context = st.session_state.get("insightflow_data_context")
comparison = st.session_state.get("insightflow_model_comparison")
model_signature = st.session_state.get("insightflow_model_signature")
if context is None:
    st.info("Load and validate data on the Data Foundation page first.")
    st.stop()
if comparison is None or model_signature is None:
    st.info("Run the three-fold comparison on the Model Performance page before requesting advice.")
    st.stop()

train = context["train"]
test = context["test"]
schema = context["schema"]

source_options = ["External benchmark", "Training data"] if test is not None else ["Training data"]
source = st.selectbox("Customer dataset", source_options)
customer_frame = test if source == "External benchmark" else train
customer = select_customer(customer_frame, schema.id_column)
if customer is None:
    st.stop()

model_key = st.selectbox(
    "Advisor model",
    list(comparison.models),
    format_func=lambda key: comparison.models[key].display_name,
)
model_result = comparison.models[model_key]

strategy_engine_signature = st.session_state.get("insightflow_strategy_engine_signature")
strategy_engines = st.session_state.get("insightflow_strategy_engines", {})
if strategy_engine_signature != model_signature or model_key not in strategy_engines:
    with st.spinner("Preparing the model explanation used by the strategy rules…"):
        strategy_engines = {
            key: build_explanation_engine(
                key,
                result.display_name,
                result.fitted_pipeline,
                train,
                schema,
            )
            for key, result in comparison.models.items()
        }
        st.session_state["insightflow_strategy_engines"] = strategy_engines
        st.session_state["insightflow_strategy_engine_signature"] = model_signature

explanation = explain_customer(
    strategy_engines[model_key], customer, schema, top_n=len(schema.features)
)

drift_warning = False
calibration_warning = False
if test is not None and comparison.external_target is not None:
    drift_warning = any(result.warning for result in calculate_drift(train, test, schema))
    calibration_warning = (
        evaluate_probabilities(
            comparison.external_target, model_result.external_probabilities
        ).metrics.expected_calibration_error
        >= 0.05
    )
synthetic_warning = any(
    issue.code in {"near_deterministic_category", "near_perfect_target_correlation"}
    for issue in context["train_report"].issues
)
reliability_concerns = drift_warning or calibration_warning or synthetic_warning

customer_id = (
    str(customer.iloc[0][schema.id_column]) if schema.id_column else str(customer.index[0])
)
advice = generate_strategy_advice(
    customer.iloc[0],
    explanation,
    customer_id=customer_id,
    reliability_concerns=reliability_concerns,
)
st.session_state["insightflow_strategy_advice"] = advice
st.session_state["insightflow_strategy_context"] = {
    "customer": customer.copy(),
    "model_key": model_key,
    "source": source,
    "model_signature": model_signature,
}

summary_columns = st.columns(4)
summary_columns[0].metric("Customer", advice.customer_id)
summary_columns[1].metric("Model churn score", f"{advice.model_score:.1%}")
summary_columns[2].metric("Score band", advice.score_band)
summary_columns[3].metric("Ranked options", len(advice.recommendations))
if reliability_concerns:
    st.error(
        "Reliability constraints are active. Confidence describes rule matching only and is capped; "
        "the model score is not a validated real-world probability."
    )

st.header("1 · Model and customer observations")
st.write(
    "These statements report model output, model drivers, or recorded business context. They are not "
    "intervention claims."
)
for observation in advice.observations:
    st.info(observation)

st.header("2 · Intervention hypotheses")
st.write(
    "These are propositions that could be tested. The current churn data does not estimate their "
    "causal effects."
)
for hypothesis in advice.intervention_hypotheses:
    st.markdown(f"- {hypothesis}")

st.header("3 · Ranked business recommendations")
st.caption(
    "Ranking combines transparent rule priority, model-score band, rule-match strength, and model-driver "
    "magnitude. It does not rank expected causal uplift."
)
for recommendation in advice.recommendations:
    with st.expander(
        f"#{recommendation.rank} · {recommendation.title}",
        expanded=recommendation.rank == 1,
    ):
        detail_columns = st.columns(3)
        detail_columns[0].metric("Category", recommendation.category)
        detail_columns[1].metric("Difficulty", recommendation.implementation_difficulty)
        detail_columns[2].metric("Rule-match confidence", recommendation.confidence_level)
        st.markdown(f"**Rationale:** {recommendation.rationale}")
        st.markdown(f"**Intervention hypothesis:** {recommendation.intervention_hypothesis}")
        st.markdown(
            f"**Expected business benefit:** {recommendation.expected_business_benefit}"
        )
        st.markdown("**Possible drawbacks:**")
        for drawback in recommendation.drawbacks:
            st.markdown(f"- {drawback}")
        st.caption(recommendation.confidence_basis)
        st.warning(recommendation.non_guarantee)

        if recommendation.scenario_assumptions:
            st.markdown("**Prepared scenario assumptions for Milestone 6**")
            scenario_frame = pd.DataFrame(
                [
                    {
                        "Feature": scenario.feature,
                        "Current value": str(scenario.current_value),
                        "Proposed scenario": str(scenario.proposed_value),
                        "Operational action": scenario.operational_action,
                        "Modeling assumption": scenario.assumption,
                    }
                    for scenario in recommendation.scenario_assumptions
                ]
            )
            st.dataframe(scenario_frame, hide_index=True, width="stretch")
            st.caption(
                "No what-if prediction has been run. These structured assumptions are inputs reserved "
                "for the next milestone."
            )
        else:
            st.caption("This governance recommendation does not require a feature-change scenario.")

st.header("Responsible AI considerations")
for note in advice.responsible_ai_notes:
    st.markdown(f"- {note}")
st.info(
    "Before operational use, define offer eligibility consistently, honor communication preferences, "
    "monitor outcomes across protected groups, and validate interventions through governed pilots."
)

with st.expander("How the advisor works"):
    st.markdown(
        "- Rules inspect the customer's model score, signed SHAP drivers, and business context.\n"
        "- Protected attributes and Customer ID are excluded from rule conditions and scenario changes.\n"
        "- Each matched rule produces a documented rationale, hypothesis, benefit, drawbacks, "
        "difficulty, and rule-match confidence.\n"
        "- Reliability concerns cap confidence because they weaken the evidence supporting the match.\n"
        "- Scenario assumptions are structured for the future simulator but do not claim an intervention effect."
    )
