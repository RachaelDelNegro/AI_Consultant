"""Consultant-style executive report assembly and safe HTML rendering."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from html import escape
from typing import Iterable

from .evaluation import BinaryMetrics
from .governance import ModelCard, ReliabilityWarning


REQUIRED_SECTION_TITLES = (
    "Executive Summary",
    "Dataset Overview",
    "Data Quality and Drift Findings",
    "Model Performance",
    "Calibration and Reliability",
    "Key Churn Drivers",
    "Responsible AI Review",
    "Fairness and Business-Segment Findings",
    "Strategy Recommendations",
    "What-If Scenario Analysis",
    "Deployment Readiness Assessment",
    "Limitations",
    "Recommended Next Steps",
)


class DeploymentStatus(str, Enum):
    NOT_RECOMMENDED = "Not recommended for production deployment"
    CONTROLLED_PILOT = "Recommended only for controlled pilot"
    BROADER_DEPLOYMENT = "Ready for broader deployment"


@dataclass(frozen=True)
class DeploymentAssessment:
    status: DeploymentStatus
    reasons: tuple[str, ...]
    conditions: tuple[str, ...]


@dataclass(frozen=True)
class ReportSection:
    title: str
    category: str
    paragraphs: tuple[str, ...]
    bullets: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReportEvidence:
    project_name: str
    model_name: str
    train_rows: int
    external_rows: int | None
    feature_count: int
    churn_rate: float
    missing_cells: int
    validation_findings: tuple[str, ...]
    drifted_features: tuple[str, ...]
    internal_metrics: BinaryMetrics
    external_metrics: BinaryMetrics | None
    reliability_warnings: tuple[ReliabilityWarning, ...]
    model_card: ModelCard
    top_drivers: tuple[str, ...]
    protected_findings: tuple[str, ...]
    business_segment_findings: tuple[str, ...]
    responsible_ai_notes: tuple[str, ...]
    strategy_findings: tuple[str, ...]
    scenario_findings: tuple[str, ...]
    synthetic_rule_concern: bool
    blocking_validation_error: bool = False


@dataclass(frozen=True)
class ExecutiveReport:
    title: str
    generated_at: str
    status: DeploymentStatus
    sections: tuple[ReportSection, ...]
    html: str


def assess_deployment_readiness(
    internal: BinaryMetrics,
    external: BinaryMetrics | None,
    warnings: Iterable[ReliabilityWarning],
    *,
    drift_detected: bool,
    synthetic_rule_concern: bool,
    blocking_validation_error: bool = False,
) -> DeploymentAssessment:
    """Apply explicit, conservative deployment gates to the available evidence."""

    warnings = tuple(warnings)
    error_warnings = tuple(item for item in warnings if item.severity == "error")
    reasons: list[str] = []
    conditions = [
        "Validate performance and calibration on representative, time-aligned real customer data.",
        "Complete data-lineage, measurement-window, privacy, and human-oversight review.",
        "Test retention interventions through controlled experiments before estimating business impact.",
    ]

    if blocking_validation_error:
        reasons.append("Blocking data-validation errors remain unresolved.")
    if external is None:
        reasons.append("No labeled external benchmark is available.")
    if drift_detected:
        reasons.append("Material train-to-external population or target drift is present.")
    if synthetic_rule_concern:
        reasons.append("Near-deterministic patterns suggest synthetic rules or non-durable behavior.")
    if external is not None and external.expected_calibration_error > 0.05:
        reasons.append(
            f"External expected calibration error is {external.expected_calibration_error:.3f}, above the 0.050 review threshold."
        )
    reasons.extend(item.message for item in error_warnings)

    critical = bool(
        blocking_validation_error
        or external is None
        or error_warnings
        or synthetic_rule_concern
        or (
            external is not None
            and drift_detected
            and external.expected_calibration_error > 0.05
        )
    )
    if critical:
        return DeploymentAssessment(
            DeploymentStatus.NOT_RECOMMENDED,
            tuple(dict.fromkeys(reasons)),
            tuple(conditions),
        )

    caution = bool(
        warnings
        or drift_detected
        or external is None
        or external.expected_calibration_error > 0.03
        or external.roc_auc < 0.75
    )
    if caution:
        if not reasons:
            reasons.append("Residual reliability limitations require bounded, monitored use.")
        return DeploymentAssessment(
            DeploymentStatus.CONTROLLED_PILOT,
            tuple(dict.fromkeys(reasons)),
            tuple(conditions),
        )

    return DeploymentAssessment(
        DeploymentStatus.BROADER_DEPLOYMENT,
        (
            "Configured performance, calibration, drift, and validation gates were met; ongoing monitoring is still required.",
        ),
        tuple(conditions),
    )


def _metric_summary(metrics: BinaryMetrics) -> str:
    return (
        f"ROC-AUC {metrics.roc_auc:.3f}; accuracy {metrics.accuracy:.3f}; precision "
        f"{metrics.precision:.3f}; recall {metrics.recall:.3f}; F1 {metrics.f1:.3f} at "
        f"threshold {metrics.threshold:.2f}."
    )


def risk_summary_language(evidence: ReportEvidence, assessment: DeploymentAssessment) -> str:
    """Return guarded risk language suitable for the executive summary."""

    concerns: list[str] = []
    if evidence.drifted_features:
        concerns.append("material external drift")
    if evidence.external_metrics and evidence.external_metrics.expected_calibration_error > 0.05:
        concerns.append("poor external calibration")
    if evidence.synthetic_rule_concern:
        concerns.append("near-deterministic or synthetic-rule behavior")
    risk_text = ", ".join(concerns) if concerns else "the remaining validation limitations"
    return (
        f"The evidence is constrained by {risk_text}. Therefore, the assessment is "
        f"‘{assessment.status.value}’. Model scores are prioritization signals, not causal "
        "estimates of customer behavior or intervention impact."
    )


def build_report_sections(
    evidence: ReportEvidence, assessment: DeploymentAssessment
) -> tuple[ReportSection, ...]:
    """Build the fixed consulting narrative with explicit evidence categories."""

    external_performance = (
        _metric_summary(evidence.external_metrics)
        if evidence.external_metrics
        else "No labeled external benchmark was available."
    )
    calibration = (
        f"External Brier score is {evidence.external_metrics.brier_score:.3f} and expected "
        f"calibration error is {evidence.external_metrics.expected_calibration_error:.3f}."
        if evidence.external_metrics
        else "External probability calibration could not be evaluated."
    )
    drift_text = (
        "Configured drift thresholds were exceeded for: " + ", ".join(evidence.drifted_features) + "."
        if evidence.drifted_features
        else "No configured train/external drift threshold was exceeded."
    )
    validation = evidence.validation_findings or ("No validation warning was recorded.",)
    drivers = evidence.top_drivers or ("Global driver analysis has not been generated.",)
    protected = evidence.protected_findings or (
        "Protected-attribute screening was not available for this report snapshot.",
    )
    segments = evidence.business_segment_findings or (
        "Business-segment screening was not available for this report snapshot.",
    )
    strategies = evidence.strategy_findings or (
        "No customer-specific Strategy Advisor state was available; generate advice before client review.",
    )
    scenarios = evidence.scenario_findings or (
        "No current What-If scenario was available. Scenario testing remains optional decision support.",
    )
    next_steps = assessment.conditions + (
        "Investigate protected-group and commercial-segment gaps with domain owners and adequate sample sizes.",
        "Define threshold costs, escalation paths, monitoring limits, and rollback criteria before any pilot.",
    )

    sections = (
        ReportSection(
            "Executive Summary",
            "Integrated assessment",
            (
                f"InsightFlow evaluated {evidence.model_name} as a churn-prioritization tool across data quality, predictive performance, explainability, Responsible AI, strategy, and scenario lenses.",
                risk_summary_language(evidence, assessment),
            ),
        ),
        ReportSection(
            "Dataset Overview",
            "Model finding",
            (
                f"The training dataset contains {evidence.train_rows:,} rows, {evidence.feature_count} model features, and an observed churn rate of {evidence.churn_rate:.1%}.",
                f"The external benchmark contains {evidence.external_rows:,} rows." if evidence.external_rows is not None else "No external dataset was supplied.",
            ),
        ),
        ReportSection(
            "Data Quality and Drift Findings",
            "Model finding / Responsible AI risk",
            (drift_text, f"The cleaned reporting dataset contains {evidence.missing_cells:,} missing cells."),
            validation,
        ),
        ReportSection(
            "Model Performance",
            "Model finding",
            (
                "Internal cross-validation: " + _metric_summary(evidence.internal_metrics),
                "External benchmark: " + external_performance,
                "Internal results are not treated as deployment evidence when external behavior materially differs.",
            ),
        ),
        ReportSection(
            "Calibration and Reliability",
            "Responsible AI risk",
            (
                calibration,
                "Probability levels should not be interpreted as validated real-world likelihoods when calibration or drift warnings are active.",
            ),
            tuple(item.message for item in evidence.reliability_warnings),
        ),
        ReportSection(
            "Key Churn Drivers",
            "Model finding / Business interpretation",
            (
                "SHAP importance describes associations learned by the fitted model. It does not identify causes of churn or guaranteed levers.",
            ),
            drivers,
        ),
        ReportSection(
            "Responsible AI Review",
            "Responsible AI risk",
            (
                "Age and Gender are audit-only by policy and are excluded from model inputs. Proxy effects and outcome disparities may still occur.",
                "Fairness metrics are screening evidence requiring contextual review; they do not establish fairness, unfairness, or discrimination on their own.",
            ),
            evidence.responsible_ai_notes,
        ),
        ReportSection(
            "Fairness and Business-Segment Findings",
            "Responsible AI risk / Operational finding",
            (
                "Protected-attribute findings and commercial-segment performance are reported separately.",
            ),
            protected + segments,
        ),
        ReportSection(
            "Strategy Recommendations",
            "Strategy hypothesis",
            (
                "Recommendations are transparent rule-based hypotheses informed by model signals and business context. They require eligibility, consent, cost, and experimental review.",
                "No recommendation is guaranteed to reduce churn.",
            ),
            strategies,
        ),
        ReportSection(
            "What-If Scenario Analysis",
            "Model sensitivity",
            (
                "Scenario results compare model responses to assumed future states. They are not forecasts of intervention uplift and do not rewrite customer history.",
            ),
            scenarios,
        ),
        ReportSection(
            "Deployment Readiness Assessment",
            "Deployment recommendation",
            (assessment.status.value + ".",),
            assessment.reasons,
        ),
        ReportSection(
            "Limitations",
            "Responsible AI risk",
            (
                "This assessment is bounded by the supplied datasets, configured thresholds, and current app state.",
            ),
            evidence.model_card.limitations,
        ),
        ReportSection(
            "Recommended Next Steps",
            "Deployment recommendation",
            ("Progress should be evidence-gated rather than driven by internal model performance alone.",),
            next_steps,
        ),
    )
    if tuple(section.title for section in sections) != REQUIRED_SECTION_TITLES:
        raise AssertionError("Executive report section contract was not satisfied.")
    return sections


def plain_language_model_card(card: ModelCard) -> tuple[str, ...]:
    external = (
        f"External ROC-AUC {card.external_performance.roc_auc:.3f}; external calibration error {card.external_performance.expected_calibration_error:.3f}."
        if card.external_performance
        else "External performance has not been measured."
    )
    return (
        f"Purpose: {card.purpose}",
        "Inputs used: " + ", ".join(card.features_used) + ".",
        "Excluded from modeling: " + (", ".join(card.excluded_features) or "none") + ".",
        f"Internal ROC-AUC {card.internal_performance.roc_auc:.3f}. {external}",
        "Primary risks: " + (" ".join(card.risks) if card.risks else "No configured warning was triggered."),
    )


def render_report_html(
    title: str,
    generated_at: str,
    assessment: DeploymentAssessment,
    sections: tuple[ReportSection, ...],
    model_card_summary: tuple[str, ...],
) -> str:
    """Render a standalone, escaped HTML consulting report."""

    color = {
        DeploymentStatus.NOT_RECOMMENDED: "#9f2d20",
        DeploymentStatus.CONTROLLED_PILOT: "#9a6700",
        DeploymentStatus.BROADER_DEPLOYMENT: "#1f6f43",
    }[assessment.status]
    section_html = []
    for index, section in enumerate(sections, start=1):
        paragraphs = "".join(f"<p>{escape(item)}</p>" for item in section.paragraphs)
        bullets = (
            "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in section.bullets) + "</ul>"
            if section.bullets
            else ""
        )
        section_html.append(
            f'<section><div class="eyebrow">{escape(section.category)}</div>'
            f"<h2>{index}. {escape(section.title)}</h2>{paragraphs}{bullets}</section>"
        )
    card_html = "".join(f"<li>{escape(item)}</li>" for item in model_card_summary)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>
body{{font-family:Inter,Arial,sans-serif;color:#1d2939;background:#f6f8fb;margin:0;line-height:1.55}}
.report{{max-width:940px;margin:0 auto;background:white;padding:56px 68px}}
.brand{{color:#3558a8;font-weight:750;letter-spacing:.08em;text-transform:uppercase}}
h1{{font-size:38px;line-height:1.15;margin:12px 0}} h2{{font-size:23px;margin:5px 0 14px}}
.meta{{color:#667085}} .status{{margin:26px 0;padding:18px 22px;border-left:7px solid {color};background:#f8fafc}}
.status strong{{color:{color};font-size:20px}} section{{padding:26px 0;border-top:1px solid #e4e7ec}}
.eyebrow{{font-size:12px;color:#667085;font-weight:700;letter-spacing:.06em;text-transform:uppercase}}
p,li{{font-size:15px}} li{{margin:7px 0}} .card{{background:#f2f4f7;border-radius:8px;padding:20px 24px;margin:20px 0 28px}}
.footer{{border-top:1px solid #e4e7ec;padding-top:20px;color:#667085;font-size:12px}}
@media print{{body{{background:white}}.report{{padding:30px;max-width:none}}section{{break-inside:avoid}}}}
</style></head><body><main class="report">
<div class="brand">InsightFlow · Responsible AI Consulting</div><h1>{escape(title)}</h1>
<div class="meta">Generated {escape(generated_at)} · Decision-support assessment</div>
<div class="status"><div>Deployment readiness</div><strong>{escape(assessment.status.value)}</strong></div>
<div class="card"><div class="eyebrow">Plain-language model card</div><ul>{card_html}</ul></div>
{''.join(section_html)}
<div class="footer">Prepared by InsightFlow. Findings are conditional on the supplied data and are not causal conclusions.</div>
</main></body></html>"""


def generate_executive_report(
    evidence: ReportEvidence,
    *,
    generated_at: datetime | None = None,
) -> ExecutiveReport:
    assessment = assess_deployment_readiness(
        evidence.internal_metrics,
        evidence.external_metrics,
        evidence.reliability_warnings,
        drift_detected=bool(evidence.drifted_features),
        synthetic_rule_concern=evidence.synthetic_rule_concern,
        blocking_validation_error=evidence.blocking_validation_error,
    )
    sections = build_report_sections(evidence, assessment)
    timestamp = (generated_at or datetime.now().astimezone()).strftime("%Y-%m-%d %H:%M %Z")
    title = f"{evidence.project_name} Executive Consulting Report"
    html = render_report_html(
        title,
        timestamp,
        assessment,
        sections,
        plain_language_model_card(evidence.model_card),
    )
    return ExecutiveReport(title, timestamp, assessment.status, sections, html)
