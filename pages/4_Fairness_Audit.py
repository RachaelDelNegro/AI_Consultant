"""InsightFlow Milestone 4: protected-attribute and business-segment audits."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.insightflow.drift import calculate_drift
from src.insightflow.evaluation import evaluate_probabilities
from src.insightflow.fairness import (
    GroupAudit,
    audit_attribute,
    band_age,
    responsible_ai_review_summary,
)


st.set_page_config(page_title="InsightFlow · Fairness Audit", page_icon="◈", layout="wide")


def render_audit(audit: GroupAudit) -> None:
    st.subheader(audit.display_name)
    for warning in audit.warnings:
        st.warning(warning.message)

    chart = audit.metrics.set_index("group")[["actual_churn_rate", "predicted_churn_rate"]]
    st.bar_chart(chart)
    display_metrics = audit.metrics[
        [
            "group",
            "sample_size",
            "actual_churn_rate",
            "predicted_churn_rate",
            "precision",
            "recall",
            "false_positive_rate",
            "false_negative_rate",
            "average_predicted_probability",
            "calibration_gap",
        ]
    ].rename(
        columns={
            "group": "Group",
            "sample_size": "Sample size",
            "actual_churn_rate": "Actual churn rate",
            "predicted_churn_rate": "Predicted churn rate",
            "precision": "Precision",
            "recall": "Recall / TPR",
            "false_positive_rate": "False positive rate",
            "false_negative_rate": "False negative rate",
            "average_predicted_probability": "Average probability",
            "calibration_gap": "Calibration gap",
        }
    )
    st.dataframe(
        display_metrics.style.format(
            {
                "Actual churn rate": "{:.1%}",
                "Predicted churn rate": "{:.1%}",
                "Precision": "{:.1%}",
                "Recall / TPR": "{:.1%}",
                "False positive rate": "{:.1%}",
                "False negative rate": "{:.1%}",
                "Average probability": "{:.1%}",
                "Calibration gap": "{:+.1%}",
            },
            na_rep="Not defined",
        ),
        hide_index=True,
        width="stretch",
    )

    disparity_frame = pd.DataFrame(
        [
            {
                "Metric": result.display_name,
                "Group gap": result.value,
                "Review threshold": result.review_threshold,
                "Screening result": "Review" if result.flagged else "Below threshold",
            }
            for result in audit.disparities
        ]
    )
    st.dataframe(
        disparity_frame.style.format(
            {"Group gap": "{:.1%}", "Review threshold": "{:.1%}"},
            na_rep="Not available",
        ),
        hide_index=True,
        width="stretch",
    )
    for result in audit.disparities:
        with st.expander(f"What {result.display_name.lower()} means"):
            st.write(result.explanation)
            st.caption(
                "The threshold is a configurable screening convention, not evidence by itself of "
                "discrimination or acceptable performance."
            )


st.title("Fairness & Segment Audit")
st.caption("Milestone 4 · Protected-attribute screening and commercial segment performance")
st.warning(
    "This audit identifies possible group disparities for review. Metrics alone cannot establish "
    "that a model is fair, unfair, discriminatory, or appropriate for deployment."
)

context = st.session_state.get("insightflow_data_context")
comparison = st.session_state.get("insightflow_model_comparison")
if context is None:
    st.info("Load and validate data on the Data Foundation page first.")
    st.stop()
if comparison is None:
    st.info("Run the three-fold comparison on the Model Performance page before auditing groups.")
    st.stop()

train = context["train"]
test = context["test"]
schema = context["schema"]

model_key = st.selectbox(
    "Model",
    list(comparison.models),
    format_func=lambda key: comparison.models[key].display_name,
)
model_result = comparison.models[model_key]
available_sources = ["Internal out-of-fold"]
if test is not None and comparison.external_target is not None:
    available_sources.insert(0, "External benchmark")
source = st.selectbox("Evaluation population", available_sources)
threshold = st.slider(
    "Decision threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.01,
    help="Changing the threshold changes predicted-positive and error-rate disparities.",
)
min_group_size = st.number_input(
    "Minimum group size for stable review",
    min_value=20,
    max_value=1000,
    value=100,
    step=20,
)

if source == "External benchmark":
    labeled_mask = test[schema.target].notna()
    audit_frame = test.loc[labeled_mask].reset_index(drop=True)
    y_true = comparison.external_target
    probabilities = model_result.external_probabilities
    drift_results = calculate_drift(train, test, schema)
    external_drift = any(result.warning for result in drift_results)
    calibration_warning = (
        evaluate_probabilities(y_true, probabilities).metrics.expected_calibration_error >= 0.05
    )
else:
    labeled_mask = train[schema.target].notna()
    audit_frame = train.loc[labeled_mask].reset_index(drop=True)
    y_true = comparison.internal_target
    probabilities = model_result.out_of_fold_probabilities
    external_drift = False
    calibration_warning = False

if len(audit_frame) != len(y_true) or len(y_true) != len(probabilities):
    st.error("Audit rows are not aligned with model predictions; rerun model comparison.")
    st.stop()

if external_drift and calibration_warning:
    st.error(
        "Reliability warning: this external population is materially drifted and "
        "miscalibrated. Group gaps are exploratory and should not drive customer decisions."
    )
elif external_drift:
    st.warning(
        "This external population is materially drifted. Group gaps require validation on "
        "representative data."
    )
elif calibration_warning:
    st.warning(
        "External probabilities are poorly calibrated. Group probability levels are not validated "
        "real-world risk estimates."
    )

st.caption(
    f"Audit population: {len(audit_frame):,} labeled rows · threshold {threshold:.2f} · "
    f"{comparison.models[model_key].display_name}"
)

protected_audits: list[GroupAudit] = []
if "age" in audit_frame:
    protected_audits.append(
        audit_attribute(
            "age_band",
            "Age bands",
            "protected",
            band_age(audit_frame["age"]),
            y_true,
            probabilities,
            threshold=threshold,
            min_group_size=int(min_group_size),
            external_drift=external_drift,
        )
    )
if "gender" in audit_frame:
    protected_audits.append(
        audit_attribute(
            "gender",
            "Gender",
            "protected",
            audit_frame["gender"],
            y_true,
            probabilities,
            threshold=threshold,
            min_group_size=int(min_group_size),
            external_drift=external_drift,
        )
    )

business_definitions = [
    ("subscription_type", "Subscription Type"),
    ("contract_length", "Contract Length"),
]
business_audits = [
    audit_attribute(
        attribute,
        display_name,
        "business",
        audit_frame[attribute],
        y_true,
        probabilities,
        threshold=threshold,
        min_group_size=int(min_group_size),
        external_drift=external_drift,
    )
    for attribute, display_name in business_definitions
    if attribute in audit_frame
]

st.header("Protected-attribute screening")
st.write(
    "Age and Gender are audit-only attributes and are not model inputs. This section checks whether "
    "model outcomes and errors differ across those groups, including through possible proxy effects."
)
if not protected_audits:
    st.info("No Age or Gender columns are available for protected-attribute screening.")
for audit in protected_audits:
    render_audit(audit)
    st.divider()

st.header("Business-segment performance")
st.write(
    "Subscription Type and Contract Length are commercial segments, not protected attributes. "
    "These tables assess consistency and operational risk across parts of the customer portfolio."
)
if not business_audits:
    st.info("No configured business-segment columns are available.")
for audit in business_audits:
    render_audit(audit)
    st.divider()

st.header("Responsible AI Review")
for statement in responsible_ai_review_summary(
    protected_audits,
    business_audits,
    external_drift=external_drift,
    external_calibration_warning=calibration_warning,
):
    st.markdown(f"- {statement}")

with st.expander("Metric interpretation guide"):
    st.markdown(
        "- **Actual churn rate:** observed share of customers who churned.\n"
        "- **Predicted churn rate:** share classified as churn at the selected threshold.\n"
        "- **Precision:** among customers flagged as churn, the share who actually churned.\n"
        "- **Recall / true positive rate:** among actual churners, the share correctly flagged.\n"
        "- **False positive rate:** among non-churners, the share incorrectly flagged.\n"
        "- **False negative rate:** among churners, the share the model missed.\n"
        "- **Average probability:** mean model churn score for the group.\n"
        "- **Calibration gap:** average probability minus actual churn rate. Positive means average "
        "over-estimation; negative means average under-estimation."
    )
