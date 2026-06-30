import unittest
from datetime import datetime, timezone

from src.insightflow.evaluation import evaluate_probabilities
from src.insightflow.governance import ModelCard, ReliabilityWarning
from src.insightflow.reporting import (
    REQUIRED_SECTION_TITLES,
    DeploymentStatus,
    ReportEvidence,
    assess_deployment_readiness,
    generate_executive_report,
    risk_summary_language,
)


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.internal = evaluate_probabilities(
            [0, 0, 0, 1, 1, 1], [0.05, 0.20, 0.30, 0.70, 0.80, 0.95]
        ).metrics
        self.external_bad = evaluate_probabilities(
            [0, 0, 0, 1, 1, 1], [0.92, 0.88, 0.85, 0.90, 0.91, 0.93]
        ).metrics
        self.external_good = evaluate_probabilities(
            [0, 0, 0, 1, 1, 1], [0.01, 0.01, 0.01, 0.99, 0.99, 0.99]
        ).metrics

    def evidence(self):
        warning = ReliabilityWarning(
            "error", "Generalization gap", "External behavior does not generalize."
        )
        card = ModelCard(
            model_name="Baseline",
            purpose="Prioritize churn review.",
            features_used=("spend", "contract"),
            excluded_features=("customer_id", "age", "gender"),
            internal_performance=self.internal,
            external_performance=self.external_bad,
            risks=(warning.message,),
            limitations=("Synthetic data may not represent customers.",),
        )
        return ReportEvidence(
            project_name="InsightFlow",
            model_name="Baseline",
            train_rows=1000,
            external_rows=200,
            feature_count=2,
            churn_rate=0.42,
            missing_cells=3,
            validation_findings=("A synthetic pattern was detected.",),
            drifted_features=("contract",),
            internal_metrics=self.internal,
            external_metrics=self.external_bad,
            reliability_warnings=(warning,),
            model_card=card,
            top_drivers=("Contract: 60.0% of aggregate importance.",),
            protected_findings=(
                "Gender: possible disparities require review; metrics do not establish discrimination.",
            ),
            business_segment_findings=("Contract: error-rate gap requires review.",),
            responsible_ai_notes=("Age and Gender remain audit-only.",),
            strategy_findings=("Test service recovery; causal effect is unproven.",),
            scenario_findings=("Score moved from 90% to 30%; this is model sensitivity.",),
            synthetic_rule_concern=True,
        )

    def test_report_contains_all_sections_in_contract_order(self):
        report = generate_executive_report(
            self.evidence(), generated_at=datetime(2026, 6, 30, 12, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(tuple(item.title for item in report.sections), REQUIRED_SECTION_TITLES)
        self.assertEqual(len(report.sections), 13)
        for title in REQUIRED_SECTION_TITLES:
            self.assertIn(title, report.html)
        self.assertIn("Plain-language model card", report.html)

    def test_current_risks_block_production_deployment(self):
        assessment = assess_deployment_readiness(
            self.internal,
            self.external_bad,
            self.evidence().reliability_warnings,
            drift_detected=True,
            synthetic_rule_concern=True,
        )
        self.assertEqual(assessment.status, DeploymentStatus.NOT_RECOMMENDED)
        self.assertTrue(any("synthetic" in reason.lower() for reason in assessment.reasons))

    def test_strong_external_evidence_can_pass_broader_gate(self):
        assessment = assess_deployment_readiness(
            self.internal,
            self.external_good,
            (),
            drift_detected=False,
            synthetic_rule_concern=False,
        )
        self.assertEqual(assessment.status, DeploymentStatus.BROADER_DEPLOYMENT)

    def test_moderate_evidence_is_limited_to_controlled_pilot(self):
        moderate = evaluate_probabilities(
            [0, 0, 0, 1, 1, 1], [0.20, 0.25, 0.30, 0.65, 0.70, 0.75]
        ).metrics
        assessment = assess_deployment_readiness(
            self.internal,
            moderate,
            (ReliabilityWarning("warning", "Review", "Residual review item."),),
            drift_detected=False,
            synthetic_rule_concern=False,
        )
        self.assertEqual(assessment.status, DeploymentStatus.CONTROLLED_PILOT)

    def test_risk_summary_is_guarded_and_non_causal(self):
        evidence = self.evidence()
        assessment = assess_deployment_readiness(
            evidence.internal_metrics,
            evidence.external_metrics,
            evidence.reliability_warnings,
            drift_detected=True,
            synthetic_rule_concern=True,
        )
        summary = risk_summary_language(evidence, assessment)
        self.assertIn("Not recommended for production deployment", summary)
        self.assertIn("not causal", summary)
        self.assertIn("poor external calibration", summary)

    def test_html_escapes_evidence_text(self):
        evidence = self.evidence()
        unsafe = ReportEvidence(
            **{**evidence.__dict__, "strategy_findings": ("<script>alert(1)</script>",)}
        )
        report = generate_executive_report(unsafe)
        self.assertNotIn("<script>alert(1)</script>", report.html)
        self.assertIn("&lt;script&gt;", report.html)


if __name__ == "__main__":
    unittest.main()
