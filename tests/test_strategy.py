import unittest

import pandas as pd

from src.insightflow.explainability import CustomerExplanation, FeatureContribution
from src.insightflow.strategy import NON_GUARANTEE, generate_strategy_advice


def contribution(feature, value, impact):
    return FeatureContribution(
        feature=feature,
        display_name=feature.replace("_", " ").title(),
        customer_value=value,
        contribution=impact,
        direction="increases" if impact >= 0 else "decreases",
    )


class StrategyAdvisorTests(unittest.TestCase):
    def explanation(self, probability=0.85):
        contributions = (
            contribution("payment_delay", 24, 1.4),
            contribution("contract_length", "Monthly", 1.2),
            contribution("support_calls", 7, 0.9),
            contribution("usage_frequency", 6, 0.4),
            contribution("last_interaction", 20, 0.2),
        )
        return CustomerExplanation(
            model_key="baseline",
            model_name="Logistic regression baseline",
            probability=probability,
            base_value=0.0,
            method="test",
            contributions=contributions,
            plain_english=(),
        )

    def high_risk_customer(self):
        return pd.Series(
            {
                "customer_id": 10,
                "age": 45,
                "gender": "Female",
                "payment_delay": 24,
                "contract_length": "Monthly",
                "support_calls": 7,
                "usage_frequency": 6,
                "last_interaction": 20,
                "subscription_type": "Basic",
            }
        )

    def test_generates_multiple_ranked_transparent_recommendations(self):
        advice = generate_strategy_advice(
            self.high_risk_customer(),
            self.explanation(),
            customer_id="10",
            reliability_concerns=True,
        )
        self.assertEqual(len(advice.recommendations), 4)
        self.assertEqual([item.rank for item in advice.recommendations], [1, 2, 3, 4])
        self.assertEqual(
            [item.ranking_score for item in advice.recommendations],
            sorted([item.ranking_score for item in advice.recommendations], reverse=True),
        )
        self.assertTrue(advice.observations)
        self.assertTrue(advice.intervention_hypotheses)

    def test_payment_contract_and_support_rules_match_customer_context(self):
        advice = generate_strategy_advice(
            self.high_risk_customer(),
            self.explanation(),
            customer_id="10",
            reliability_concerns=False,
            max_recommendations=5,
        )
        ids = {item.strategy_id for item in advice.recommendations}
        self.assertIn("payment_friction", ids)
        self.assertIn("contract_value_review", ids)
        self.assertIn("service_recovery", ids)

    def test_recommendations_include_required_decision_support_fields(self):
        advice = generate_strategy_advice(
            self.high_risk_customer(), self.explanation(), customer_id="10", reliability_concerns=True
        )
        for item in advice.recommendations:
            self.assertTrue(item.rationale)
            self.assertTrue(item.expected_business_benefit)
            self.assertTrue(item.drawbacks)
            self.assertIn(item.implementation_difficulty, {"Low", "Medium", "High"})
            self.assertIn(item.confidence_level, {"Low", "Moderate", "High"})
            self.assertEqual(item.non_guarantee, NON_GUARANTEE)
            self.assertIn("not guaranteed", item.non_guarantee)

    def test_scenario_assumptions_exclude_protected_fields(self):
        advice = generate_strategy_advice(
            self.high_risk_customer(), self.explanation(), customer_id="10", reliability_concerns=True
        )
        scenario_features = {
            scenario.feature
            for item in advice.recommendations
            for scenario in item.scenario_assumptions
        }
        self.assertFalse(scenario_features & {"age", "gender", "customer_id"})
        self.assertTrue(scenario_features & {"payment_delay", "support_calls", "contract_length"})

    def test_reliability_concerns_cap_rule_match_confidence(self):
        advice = generate_strategy_advice(
            self.high_risk_customer(), self.explanation(), customer_id="10", reliability_concerns=True
        )
        self.assertTrue(all(item.confidence_score <= 0.65 for item in advice.recommendations))
        self.assertTrue(all("not confidence" in item.confidence_basis for item in advice.recommendations))

    def test_lower_score_customer_receives_non_aggressive_fallbacks(self):
        customer = pd.Series({"customer_id": 2, "subscription_type": "Premium"})
        explanation = CustomerExplanation(
            model_key="baseline",
            model_name="Logistic regression baseline",
            probability=0.20,
            base_value=0.0,
            method="test",
            contributions=(contribution("subscription_type", "Premium", -0.2),),
            plain_english=(),
        )
        advice = generate_strategy_advice(
            customer, explanation, customer_id="2", reliability_concerns=False
        )
        ids = {item.strategy_id for item in advice.recommendations}
        self.assertEqual(len(advice.recommendations), 3)
        self.assertIn("experience_checkin", ids)
        self.assertIn("monitor_signals", ids)
        self.assertIn("controlled_pilot", ids)
        self.assertNotIn("contract_value_review", ids)

    def test_generation_is_deterministic(self):
        kwargs = dict(customer_id="10", reliability_concerns=True)
        first = generate_strategy_advice(self.high_risk_customer(), self.explanation(), **kwargs)
        second = generate_strategy_advice(self.high_risk_customer(), self.explanation(), **kwargs)
        self.assertEqual(first.recommendations, second.recommendations)


if __name__ == "__main__":
    unittest.main()
