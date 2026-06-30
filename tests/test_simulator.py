import unittest

import numpy as np
import pandas as pd

from src.insightflow.explainability import build_explanation_engine
from src.insightflow.modeling import build_model_pipelines
from src.insightflow.schema import SchemaMapping
from src.insightflow.simulator import (
    apply_scenario,
    build_scenario_constraints,
    evaluate_customer_state,
    run_what_if,
    scenario_changes_from_recommendation,
    validate_scenario_changes,
)


class WhatIfSimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = SchemaMapping(
            target="churn",
            id_column="customer_id",
            protected_attributes=("age", "gender"),
            numeric_features=(
                "tenure",
                "usage_frequency",
                "support_calls",
                "payment_delay",
                "total_spend",
                "last_interaction",
            ),
            categorical_features=("subscription_type", "contract_length"),
            positive_target=1,
        )
        rng = np.random.default_rng(21)
        rows = 240
        payment = np.resize(np.arange(31), rows)
        support = np.resize(np.arange(11), rows)
        usage = np.resize(np.arange(1, 31), rows)
        contract = np.resize(["Monthly", "Quarterly", "Annual"], rows)
        subscription = np.resize(["Basic", "Standard", "Premium"], rows)
        churn = ((payment > 15) | (support > 6) | (contract == "Monthly")).astype(int)
        cls.train = pd.DataFrame(
            {
                "customer_id": range(rows),
                "age": rng.integers(18, 66, rows),
                "gender": np.where(np.arange(rows) % 2, "Female", "Male"),
                "tenure": rng.integers(1, 61, rows),
                "usage_frequency": usage,
                "support_calls": support,
                "payment_delay": payment,
                "subscription_type": subscription,
                "contract_length": contract,
                "total_spend": rng.integers(100, 1001, rows),
                "last_interaction": rng.integers(1, 31, rows),
                "churn": churn,
            }
        )
        _, pipeline = build_model_pipelines(cls.schema)["baseline"]
        pipeline.fit(cls.train[list(cls.schema.features)], churn)
        cls.engine = build_explanation_engine(
            "baseline",
            "Logistic regression baseline",
            pipeline,
            cls.train,
            cls.schema,
            background_size=40,
        )
        cls.constraints = build_scenario_constraints(cls.train, cls.schema)
        cls.customer = pd.DataFrame(
            [
                {
                    "customer_id": 999,
                    "age": 45,
                    "gender": "Female",
                    "tenure": 20,
                    "usage_frequency": 6,
                    "support_calls": 8,
                    "payment_delay": 25,
                    "subscription_type": "Basic",
                    "contract_length": "Monthly",
                    "total_spend": 450,
                    "last_interaction": 20,
                    "churn": 1,
                }
            ]
        )

    def test_constraints_allow_only_approved_actionable_fields(self):
        self.assertIn("payment_delay", self.constraints.actionable_features)
        self.assertIn("contract_length", self.constraints.actionable_features)
        self.assertIn("total_spend", self.constraints.actionable_features)
        self.assertNotIn("age", self.constraints.actionable_features)
        self.assertNotIn("gender", self.constraints.actionable_features)
        self.assertNotIn("customer_id", self.constraints.actionable_features)
        self.assertNotIn("churn", self.constraints.actionable_features)

    def test_prohibited_fields_raise_validation_errors(self):
        for feature in ("age", "gender", "customer_id", "churn"):
            with self.assertRaises(ValueError):
                validate_scenario_changes({feature: 0}, self.constraints, self.schema)

    def test_invalid_ranges_and_categories_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_scenario_changes({"payment_delay": 999}, self.constraints, self.schema)
        with self.assertRaises(ValueError):
            validate_scenario_changes(
                {"contract_length": "Lifetime"}, self.constraints, self.schema
            )

    def test_apply_scenario_does_not_mutate_current_customer(self):
        scenario = apply_scenario(
            self.customer,
            {"payment_delay": 0, "contract_length": "Annual"},
            self.constraints,
            self.schema,
        )
        self.assertEqual(self.customer.iloc[0]["payment_delay"], 25)
        self.assertEqual(self.customer.iloc[0]["contract_length"], "Monthly")
        self.assertEqual(scenario.iloc[0]["payment_delay"], 0)
        self.assertEqual(scenario.iloc[0]["contract_length"], "Annual")

    def test_probability_explanations_and_recommendations_refresh(self):
        current = evaluate_customer_state(
            self.customer,
            self.engine,
            self.schema,
            customer_id="999",
            reliability_concerns=True,
        )
        result = run_what_if(
            self.customer,
            {
                "payment_delay": 0,
                "support_calls": 0,
                "usage_frequency": 25,
                "contract_length": "Annual",
                "last_interaction": 5,
            },
            self.engine,
            self.schema,
            self.constraints,
            customer_id="999",
            reliability_concerns=True,
            current_state=current,
        )
        self.assertNotAlmostEqual(
            result.current.explanation.probability,
            result.scenario.explanation.probability,
        )
        self.assertEqual(len(result.driver_shifts), len(self.schema.features))
        self.assertNotEqual(
            [item.strategy_id for item in result.current.advice.recommendations],
            [item.strategy_id for item in result.scenario.advice.recommendations],
        )
        self.assertTrue(
            result.strategy_shift.added_strategy_ids
            or result.strategy_shift.removed_strategy_ids
            or result.strategy_shift.rank_changes
        )

    def test_current_vs_scenario_comparison_records_changes_and_warnings(self):
        result = run_what_if(
            self.customer,
            {"payment_delay": 10},
            self.engine,
            self.schema,
            self.constraints,
            customer_id="999",
            reliability_concerns=True,
        )
        self.assertEqual(result.changes[0].current_value, 25)
        self.assertEqual(result.changes[0].scenario_value, 10)
        self.assertTrue(any("future states" in warning for warning in result.warnings))
        self.assertTrue(any("model sensitivity" in warning for warning in result.warnings))
        self.assertTrue(any("reliability" in warning.lower() for warning in result.warnings))

    def test_structured_strategy_assumption_becomes_scenario_change(self):
        state = evaluate_customer_state(
            self.customer,
            self.engine,
            self.schema,
            customer_id="999",
            reliability_concerns=True,
        )
        recommendation = next(
            item for item in state.advice.recommendations if item.scenario_assumptions
        )
        changes = scenario_changes_from_recommendation(recommendation)
        validated = validate_scenario_changes(changes, self.constraints, self.schema)
        self.assertTrue(validated)
        self.assertEqual(set(changes), {item.feature for item in recommendation.scenario_assumptions})


if __name__ == "__main__":
    unittest.main()
