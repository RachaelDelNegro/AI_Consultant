"""InsightFlow Milestone 7: integrated executive consulting report."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.insightflow.drift import calculate_drift
from src.insightflow.evaluation import evaluate_probabilities
from src.insightflow.explainability import build_explanation_engine, global_feature_importance
from src.insightflow.fairness import (
    GroupAudit,
    audit_attribute,
    band_age,
    responsible_ai_review_summary,
)
from src.insightflow.governance import assess_reliability, build_model_card
from src.insightflow.reporting import ReportEvidence, generate_executive_report


st.set_page_config(page_title="InsightFlow · Executive Report", page_icon="◈", layout="wide")


def audit_summary(audit: GroupAudit) -> str:
    flagged = [item for item in audit.disparities if item.flagged]
    if not flagged:
        return (
            f"{audit.display_name}: no configured disparity screening threshold was exceeded; "
            "this is not a fairness or performance verdict."
        )
    details = ", ".join(f"{item.display_name} {item.value:.1%}" for item in flagged)
    return (
        f"{audit.display_name}: possible disparities requiring review were flagged for {details}. "
        "Metrics alone do not establish discrimination."
    )


def build_audits(frame, target, probabilities, *, threshold, external_drift):
    protected: list[GroupAudit] = []
    business: list[GroupAudit] = []
    if "age" in frame:
        protected.append(
            audit_attribute(
                "age_band", "Age bands", "protected", band_age(frame["age"]), target,
                probabilities, threshold=threshold, external_drift=external_drift,
            )
        )
    if "gender" in frame:
        protected.append(
            audit_attribute(
                "gender", "Gender", "protected", frame["gender"], target, probabilities,
                threshold=threshold, external_drift=external_drift,
            )
        )
    for feature, label in (
        ("subscription_type", "Subscription Type"),
        ("contract_length", "Contract Length"),
    ):
        if feature in frame:
            business.append(
                audit_attribute(
                    feature, label, "business", frame[feature], target, probabilities,
                    threshold=threshold, external_drift=external_drift,
                )
            )
    return protected, business


def current_strategy_findings(model_key: str, model_signature: str) -> tuple[str, ...]:
    advice = st.session_state.get("insightflow_strategy_advice")
    context = st.session_state.get("insightflow_strategy_context", {})
    if not advice or context.get("model_key") != model_key or context.get("model_signature") != model_signature:
        scenario = st.session_state.get("insightflow_what_if_result")
        scenario_context = st.session_state.get("insightflow_what_if_context", {})
        if (
            not scenario
            or scenario_context.get("model_key") != model_key
            or scenario_context.get("model_signature") != model_signature
        ):
            return ()
        advice = scenario.current.advice
    return tuple(
        f"#{item.rank} {item.title}: {item.rationale} Expected benefit: "
        f"{item.expected_business_benefit} Difficulty: {item.implementation_difficulty}; "
        f"rule-match confidence: {item.confidence_level}. {item.non_guarantee}"
        for item in advice.recommendations
    )


def current_scenario_findings(model_key: str, model_signature: str) -> tuple[str, ...]:
    result = st.session_state.get("insightflow_what_if_result")
    context = st.session_state.get("insightflow_what_if_context", {})
    if not result or context.get("model_key") != model_key or context.get("model_signature") != model_signature:
        return ()
    changes = ", ".join(
        f"{item.feature.replace('_', ' ').title()}: {item.current_value} → {item.scenario_value}"
        for item in result.changes
    ) or "No input differed from the current state"
    return (
        f"Customer {context.get('customer_id', 'selected')}: current model score "
        f"{result.current.explanation.probability:.1%}; scenario model score "
        f"{result.scenario.explanation.probability:.1%}; sensitivity "
        f"{result.probability_change:+.1%}.",
        "Scenario assumptions: " + changes + ".",
        "This difference is model sensitivity, not expected intervention impact or evidence of causality.",
    )


st.title("Executive Consulting Report")
st.caption("Milestone 7 · Integrated evidence, governance assessment, and deployment recommendation")
st.info(
    "The report freezes a point-in-time evidence snapshot from the current app session. Customer-level "
    "strategy and scenario sections are included only when they match the selected model."
)

context = st.session_state.get("insightflow_data_context")
comparison = st.session_state.get("insightflow_model_comparison")
model_signature = st.session_state.get("insightflow_model_signature")
if context is None:
    st.warning("Load and validate data on the Data Foundation page first.")
    st.stop()
if comparison is None or model_signature is None:
    st.warning("Run the model comparison before generating an executive report.")
    st.stop()

train = context["train"]
test = context["test"]
schema = context["schema"]
model_key = st.selectbox(
    "Model used for the report",
    list(comparison.models),
    format_func=lambda key: comparison.models[key].display_name,
)
threshold = st.slider(
    "Reporting threshold", 0.05, 0.95, 0.50, 0.01,
    help="The report records this operating threshold; it does not optimize on the external benchmark.",
)
model_result = comparison.models[model_key]

if st.button("Generate evidence snapshot", type="primary"):
    with st.spinner("Integrating validation, model, explanation, fairness, strategy, and scenario evidence…"):
        internal = evaluate_probabilities(
            comparison.internal_target,
            model_result.out_of_fold_probabilities,
            threshold=threshold,
        ).metrics
        external = None
        if comparison.external_target is not None and model_result.external_probabilities is not None:
            external = evaluate_probabilities(
                comparison.external_target,
                model_result.external_probabilities,
                threshold=threshold,
            ).metrics

        drift_results = calculate_drift(train, test, schema) if test is not None else []
        drifted = tuple(item.feature for item in drift_results if item.warning)
        warnings = tuple(
            assess_reliability(
                internal,
                external,
                drift_results=drift_results,
                validation_issues=context["train_report"].issues,
            )
        )
        card = build_model_card(model_result.display_name, schema, internal, external, list(warnings))

        engine = build_explanation_engine(
            model_key,
            model_result.display_name,
            model_result.fitted_pipeline,
            train,
            schema,
        )
        importance = global_feature_importance(engine, train, schema)
        top_drivers = tuple(
            f"{row.display_name}: {row.importance_share:.1%} of aggregate absolute SHAP importance."
            for row in importance.head(7).itertuples()
        )

        if test is not None and external is not None:
            labeled_mask = test[schema.target].notna()
            audit_frame = test.loc[labeled_mask].reset_index(drop=True)
            audit_target = comparison.external_target
            audit_probabilities = model_result.external_probabilities
            external_drift = bool(drifted)
            calibration_warning = external.expected_calibration_error >= 0.05
        else:
            labeled_mask = train[schema.target].notna()
            audit_frame = train.loc[labeled_mask].reset_index(drop=True)
            audit_target = comparison.internal_target
            audit_probabilities = model_result.out_of_fold_probabilities
            external_drift = False
            calibration_warning = False
        protected, business = build_audits(
            audit_frame,
            audit_target,
            audit_probabilities,
            threshold=threshold,
            external_drift=external_drift,
        )
        rai_notes = responsible_ai_review_summary(
            protected,
            business,
            external_drift=external_drift,
            external_calibration_warning=calibration_warning,
        )

        train_issues = tuple(issue.message for issue in context["train_report"].issues)
        if context.get("test_report"):
            train_issues += tuple(
                "External benchmark: " + issue.message
                for issue in context["test_report"].issues
            )
        synthetic = any(
            issue.code in {"near_deterministic_category", "near_perfect_target_correlation"}
            for issue in context["train_report"].issues
        )
        churn_rate = (
            train[schema.target].astype(str) == str(schema.positive_target)
        ).mean()
        evidence = ReportEvidence(
            project_name="InsightFlow",
            model_name=model_result.display_name,
            train_rows=len(train),
            external_rows=len(test) if test is not None else None,
            feature_count=len(schema.features),
            churn_rate=float(churn_rate),
            missing_cells=int(train.loc[:, list(schema.mapped_columns)].isna().sum().sum()),
            validation_findings=train_issues,
            drifted_features=drifted,
            internal_metrics=internal,
            external_metrics=external,
            reliability_warnings=warnings,
            model_card=card,
            top_drivers=top_drivers,
            protected_findings=tuple(audit_summary(item) for item in protected),
            business_segment_findings=tuple(audit_summary(item) for item in business),
            responsible_ai_notes=rai_notes,
            strategy_findings=current_strategy_findings(model_key, model_signature),
            scenario_findings=current_scenario_findings(model_key, model_signature),
            synthetic_rule_concern=synthetic,
            blocking_validation_error=bool(context["train_report"].errors),
        )
        report = generate_executive_report(evidence)
        st.session_state["insightflow_executive_report"] = report
        st.session_state["insightflow_executive_report_context"] = {
            "model_key": model_key,
            "threshold": threshold,
            "model_signature": model_signature,
        }

report = st.session_state.get("insightflow_executive_report")
report_context = st.session_state.get("insightflow_executive_report_context", {})
if report is None:
    st.write(
        "Generate the report after choosing a model and operating threshold. The HTML output is "
        "standalone and suitable for browser viewing, printing, or sharing as a review artifact."
    )
    st.stop()

if (
    report_context.get("model_key") != model_key
    or report_context.get("threshold") != threshold
    or report_context.get("model_signature") != model_signature
):
    st.warning("The displayed report uses an earlier selection. Generate a new snapshot to update it.")

if report.status.value == "Not recommended for production deployment":
    st.error(report.status.value)
elif report.status.value == "Recommended only for controlled pilot":
    st.warning(report.status.value)
else:
    st.success(report.status.value)

st.download_button(
    "Download standalone HTML report",
    data=report.html.encode("utf-8"),
    file_name="insightflow_executive_report.html",
    mime="text/html",
)
with st.expander("Report evidence contract", expanded=False):
    st.write(
        "Model findings, business interpretations, Responsible AI risks, strategy hypotheses, "
        "model-sensitivity scenarios, and deployment recommendations are labeled separately."
    )

st.html(report.html)
