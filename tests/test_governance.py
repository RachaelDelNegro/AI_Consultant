import unittest

from src.insightflow.drift import DriftResult
from src.insightflow.evaluation import evaluate_probabilities
from src.insightflow.governance import assess_reliability, build_model_card
from src.insightflow.schema import SchemaMapping
from src.insightflow.validation import ValidationIssue


class GovernanceTests(unittest.TestCase):
    def setUp(self):
        self.internal = evaluate_probabilities([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]).metrics
        self.external = evaluate_probabilities([0, 0, 1, 1], [0.7, 0.8, 0.7, 0.8]).metrics

    def test_reliability_flags_drift_and_synthetic_rules(self):
        warnings = assess_reliability(
            self.internal,
            self.external,
            drift_results=[DriftResult("spend", "numeric", 0.4, 0.25, True, "")],
            validation_issues=[
                ValidationIssue("warning", "near_deterministic_category", "rule", "plan")
            ],
        )
        titles = {warning.title for warning in warnings}
        self.assertIn("Population drift detected", titles)
        self.assertIn("Near-deterministic training behavior", titles)
        self.assertIn("Prediction collapse", titles)

    def test_model_card_records_policy_exclusions_and_governance_limitation(self):
        schema = SchemaMapping(
            target="churn",
            id_column="customer_id",
            protected_attributes=("age", "gender"),
            numeric_features=("spend",),
        )
        card = build_model_card("Baseline", schema, self.internal, self.external, [])
        self.assertEqual(card.excluded_features, ("customer_id", "age", "gender"))
        self.assertTrue(any("measurement windows" in item for item in card.limitations))


if __name__ == "__main__":
    unittest.main()
