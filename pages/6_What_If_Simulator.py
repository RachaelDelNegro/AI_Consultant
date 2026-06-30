"""InsightFlow Milestone 6: transparent current-versus-scenario model sensitivity."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src.insightflow.drift import calculate_drift
from src.insightflow.evaluation import evaluate_probabilities
from src.insightflow.explainability import build_explanation_engine
from src.insightflow.simulator import (
    build_scenario_constraints,
    evaluate_customer_state,
    run_what_if,
    scenario_changes_from_recommendation,
)


st.set_page_config(page_title="InsightFlow · What-If Simulator", page_icon="◈", layout="wide")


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


def values_differ(current: object, scenario: object) -> bool:
    try:
        return not math.isclose(float(current), float(scenario), rel_tol=0, abs_tol=1e-9)
    except (TypeError, ValueError):
        return str(current) != str(scenario)


def driver_frame(explanation: object, top_n: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Driver": item.display_name,
                "Value": str(item.customer_value),
                "Direction": "Upward signal" if item.contribution >= 0 else "Downward signal",
                "SHAP contribution": item.contribution,
            }
            for item in explanation.contributions[:top_n]
        ]
    )


def recommendation_frame(advice: object) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Rank": item.rank,
                "Strategy": item.title,
                "Category": item.category,
                "Difficulty": item.implementation_difficulty,
                "Rule-match confidence": item.confidence_level,
            }
            for item in advice.recommendations
        ]
    )


st.title("What-If Simulator")
st.caption("Milestone 6 · Model sensitivity and strategy comparison")
st.warning(
    "What-if results show how the fitted model responds to assumed inputs. They do not show what an "
    "intervention will cause, and a lower model score is not a guaranteed reduction in churn."
)

context = st.session_state.get("insightflow_data_context")
comparison = st.session_state.get("insightflow_model_comparison")
model_signature = st.session_state.get("insightflow_model_signature")
if context is None:
    st.info("Load and validate data on the Data Foundation page first.")
    st.stop()
if comparison is None or model_signature is None:
    st.info("Run the three-fold comparison on the Model Performance page before simulating scenarios.")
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
    "Simulation model",
    list(comparison.models),
    format_func=lambda key: comparison.models[key].display_name,
)
model_result = comparison.models[model_key]

simulator_engine_signature = st.session_state.get("insightflow_simulator_engine_signature")
simulator_engines = st.session_state.get("insightflow_simulator_engines", {})
if simulator_engine_signature != model_signature or model_key not in simulator_engines:
    with st.spinner("Preparing model explanations for current and scenario states…"):
        simulator_engines = {
            key: build_explanation_engine(
                key,
                result.display_name,
                result.fitted_pipeline,
                train,
                schema,
            )
            for key, result in comparison.models.items()
        }
        st.session_state["insightflow_simulator_engines"] = simulator_engines
        st.session_state["insightflow_simulator_engine_signature"] = model_signature
engine = simulator_engines[model_key]

drift_warning = False
calibration_warning = False
if test is not None and comparison.external_target is not None:
    drift_warning = any(item.warning for item in calculate_drift(train, test, schema))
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
if reliability_concerns:
    st.error(
        "Model reliability warnings are active: drift, calibration failure, or synthetic-rule behavior "
        "limits the credibility of both current and scenario scores."
    )

customer_id = (
    str(customer.iloc[0][schema.id_column]) if schema.id_column else str(customer.index[0])
)
constraints = build_scenario_constraints(train, schema)
current_state = evaluate_customer_state(
    customer,
    engine,
    schema,
    customer_id=customer_id,
    reliability_concerns=reliability_concerns,
)

st.header("Current customer snapshot")
snapshot_columns = st.columns(3)
snapshot_columns[0].metric("Customer", customer_id)
snapshot_columns[1].metric(
    "Current model churn score", f"{current_state.explanation.probability:.1%}"
)
snapshot_columns[2].metric("Current score band", current_state.advice.score_band)

current_columns = st.columns(2)
with current_columns[0]:
    st.subheader("Current top model drivers")
    current_drivers = driver_frame(current_state.explanation)
    st.dataframe(
        current_drivers.style.format({"SHAP contribution": "{:+.3f}"}),
        hide_index=True,
        width="stretch",
    )
with current_columns[1]:
    st.subheader("Current recommended strategies")
    st.dataframe(
        recommendation_frame(current_state.advice), hide_index=True, width="stretch"
    )

st.header("Build a scenario")
preset_recommendations = [
    item for item in current_state.advice.recommendations if item.scenario_assumptions
]
preset_options = ["Manual · start from current values"] + [
    f"Strategy #{item.rank} · {item.title}" for item in preset_recommendations
]
preset_label = st.selectbox(
    "Scenario starting point",
    preset_options,
    help="Strategy presets use the structured future-state assumptions prepared by the Advisor.",
)
preset_changes: dict[str, object] = {}
preset_id = "manual"
if preset_label != preset_options[0]:
    selected_index = preset_options.index(preset_label) - 1
    selected_recommendation = preset_recommendations[selected_index]
    preset_changes = scenario_changes_from_recommendation(selected_recommendation)
    preset_id = selected_recommendation.strategy_id
    st.info(
        "This preset copies the Advisor's modeling assumptions. You may adjust them before comparing states."
    )

st.caption(
    "Editable: Payment Delay, Support Calls, Usage Frequency, Total Spend, Last Interaction, "
    "Subscription Type, and Contract Length when present in the model. Locked: Age, Gender, "
    "Customer ID, and Churn."
)

scenario_values: dict[str, object] = {}
numeric_features = [
    feature for feature in constraints.actionable_features if feature in constraints.numeric
]
categorical_features = [
    feature for feature in constraints.actionable_features if feature in constraints.categorical
]

numeric_columns = st.columns(2)
for index, feature in enumerate(numeric_features):
    constraint = constraints.numeric[feature]
    current_value = customer.iloc[0][feature]
    default_value = preset_changes.get(feature, current_value)
    label = feature.replace("_", " ").title()
    key = f"sim_{model_signature}_{source}_{customer_id}_{model_key}_{preset_id}_{feature}"
    with numeric_columns[index % 2]:
        if constraint.integer_like:
            scenario_values[feature] = st.number_input(
                label,
                min_value=int(round(constraint.minimum)),
                max_value=int(round(constraint.maximum)),
                value=int(round(float(default_value))),
                step=max(1, int(round(constraint.step))),
                key=key,
            )
        else:
            scenario_values[feature] = st.number_input(
                label,
                min_value=float(constraint.minimum),
                max_value=float(constraint.maximum),
                value=float(default_value),
                step=float(constraint.step),
                key=key,
            )

categorical_columns = st.columns(2)
for index, feature in enumerate(categorical_features):
    current_value = str(customer.iloc[0][feature])
    default_value = str(preset_changes.get(feature, current_value))
    options = list(constraints.categorical[feature])
    if current_value not in options:
        options.insert(0, current_value)
    selected_index = options.index(default_value) if default_value in options else options.index(current_value)
    key = f"sim_{model_signature}_{source}_{customer_id}_{model_key}_{preset_id}_{feature}"
    with categorical_columns[index % 2]:
        scenario_values[feature] = st.selectbox(
            feature.replace("_", " ").title(), options, index=selected_index, key=key
        )

changes = {
    feature: value
    for feature, value in scenario_values.items()
    if values_differ(customer.iloc[0][feature], value)
}

try:
    result = run_what_if(
        customer,
        changes,
        engine,
        schema,
        constraints,
        customer_id=customer_id,
        reliability_concerns=reliability_concerns,
        current_state=current_state,
    )
except ValueError as exc:
    st.error(f"Scenario validation failed: {exc}")
    st.stop()

st.session_state["insightflow_what_if_result"] = result
st.session_state["insightflow_what_if_context"] = {
    "customer_id": customer_id,
    "model_key": model_key,
    "source": source,
    "model_signature": model_signature,
}

for warning in result.warnings:
    st.warning(warning)

st.header("Current State vs Scenario State")
comparison_columns = st.columns(3)
comparison_columns[0].metric(
    "Current model score", f"{result.current.explanation.probability:.1%}"
)
comparison_columns[1].metric(
    "Scenario model score", f"{result.scenario.explanation.probability:.1%}"
)
comparison_columns[2].metric(
    "Model-score movement",
    f"{result.probability_change:+.1%}",
    help="This is model sensitivity, not expected intervention impact.",
)

if result.changes:
    st.subheader("Scenario assumptions applied")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Feature": item.feature.replace("_", " ").title(),
                    "Current": str(item.current_value),
                    "Scenario": str(item.scenario_value),
                    "Interpretation": item.interpretation,
                }
                for item in result.changes
            ]
        ),
        hide_index=True,
        width="stretch",
    )
else:
    st.info("Scenario inputs match the current state; model outputs are therefore unchanged.")

state_columns = st.columns(2)
with state_columns[0]:
    st.subheader("Current drivers")
    st.dataframe(
        driver_frame(result.current.explanation).style.format(
            {"SHAP contribution": "{:+.3f}"}
        ),
        hide_index=True,
        width="stretch",
    )
with state_columns[1]:
    st.subheader("Scenario drivers")
    st.dataframe(
        driver_frame(result.scenario.explanation).style.format(
            {"SHAP contribution": "{:+.3f}"}
        ),
        hide_index=True,
        width="stretch",
    )

st.subheader("Driver movement")
st.dataframe(
    pd.DataFrame(
        [
            {
                "Driver": item.display_name,
                "Current contribution": item.current_contribution,
                "Scenario contribution": item.scenario_contribution,
                "Change": item.contribution_change,
            }
            for item in result.driver_shifts
        ]
    ).style.format(
        {
            "Current contribution": "{:+.3f}",
            "Scenario contribution": "{:+.3f}",
            "Change": "{:+.3f}",
        }
    ),
    hide_index=True,
    width="stretch",
)

strategy_columns = st.columns(2)
with strategy_columns[0]:
    st.subheader("Current strategy ranking")
    st.dataframe(
        recommendation_frame(result.current.advice), hide_index=True, width="stretch"
    )
with strategy_columns[1]:
    st.subheader("Scenario strategy ranking")
    st.dataframe(
        recommendation_frame(result.scenario.advice), hide_index=True, width="stretch"
    )

st.subheader("Strategy ranking changes")
if (
    result.strategy_shift.added_strategy_ids
    or result.strategy_shift.removed_strategy_ids
    or result.strategy_shift.rank_changes
):
    if result.strategy_shift.added_strategy_ids:
        st.markdown("**Added:** " + ", ".join(result.strategy_shift.added_strategy_ids))
    if result.strategy_shift.removed_strategy_ids:
        st.markdown("**Removed:** " + ", ".join(result.strategy_shift.removed_strategy_ids))
    for rank_change in result.strategy_shift.rank_changes:
        st.markdown(f"- {rank_change}")
else:
    st.write("The ranked strategy set is unchanged for this scenario.")

st.info(
    "Consulting interpretation: use this comparison to identify assumptions worth validating. Do not "
    "present the score movement as forecasted retention uplift or evidence that the intervention works."
)
