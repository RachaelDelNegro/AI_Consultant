import unittest

import numpy as np
import pandas as pd

from src.insightflow.explainability import (
    build_explanation_engine,
    explain_customer,
    explanation_stability_notes,
    global_feature_importance,
    plain_english_driver,
)
from src.insightflow.modeling import fit_model_comparison
from src.insightflow.schema import SchemaMapping


class ExplainabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = SchemaMapping(
            target="churn",
            id_column="customer_id",
            protected_attributes=("age", "gender"),
            numeric_features=("tenure", "spend"),
            categorical_features=("plan",),
            positive_target=1,
        )
        rng = np.random.default_rng(7)
        rows = 100
        tenure = rng.integers(1, 60, rows)
        spend = rng.normal(500, 90, rows)
        plan = np.where(np.arange(rows) % 2, "Basic", "Premium")
        churn = ((tenure < 25) | ((plan == "Basic") & (spend < 500))).astype(int)
        cls.frame = pd.DataFrame(
            {
                "customer_id": range(rows),
                "age": rng.integers(18, 70, rows),
                "gender": np.where(np.arange(rows) % 2, "F", "M"),
                "tenure": tenure,
                "spend": spend,
                "plan": plan,
                "churn": churn,
            }
        )
        cls.comparison = fit_model_comparison(
            cls.frame,
            cls.schema,
            folds=2,
            challenger_max_iter=10,
        )
        cls.engines = {
            key: build_explanation_engine(
                key,
                result.display_name,
                result.fitted_pipeline,
                cls.frame,
                cls.schema,
                background_size=30,
            )
            for key, result in cls.comparison.models.items()
        }

    def test_encoded_features_map_back_to_source_names(self):
        for engine in self.engines.values():
            self.assertEqual(len(engine.encoded_feature_names), len(engine.source_feature_names))
            self.assertEqual(set(engine.source_feature_names), set(self.schema.features))
            self.assertNotIn("customer_id", engine.source_feature_names)
            self.assertNotIn("age", engine.source_feature_names)

    def test_customer_explanation_shape_and_probability(self):
        customer = self.frame.iloc[[0]]
        for engine in self.engines.values():
            explanation = explain_customer(engine, customer, self.schema, top_n=3)
            self.assertEqual(len(explanation.contributions), 3)
            self.assertEqual(len(explanation.plain_english), 3)
            self.assertGreaterEqual(explanation.probability, 0)
            self.assertLessEqual(explanation.probability, 1)
            self.assertTrue(all(item.feature in self.schema.features for item in explanation.contributions))

    def test_global_importance_has_original_feature_names(self):
        for engine in self.engines.values():
            importance = global_feature_importance(
                engine, self.frame, self.schema, sample_size=50
            )
            self.assertEqual(set(importance["feature"]), set(self.schema.features))
            self.assertEqual(importance["rank"].tolist(), list(range(1, len(self.schema.features) + 1)))
            self.assertAlmostEqual(float(importance["importance_share"].sum()), 1.0)

    def test_plain_english_is_associative_not_causal(self):
        explanation = explain_customer(
            self.engines["baseline"], self.frame.iloc[[0]], self.schema, top_n=3
        )
        text = " ".join(explanation.plain_english).lower()
        self.assertIn("signal", text)
        for prohibited in ("will cause", "will decrease", "changing this", "because it caused"):
            self.assertNotIn(prohibited, text)

    def test_stability_notes_compare_models(self):
        customer = self.frame.iloc[[0]]
        explanations = {
            key: explain_customer(engine, customer, self.schema, top_n=5)
            for key, engine in self.engines.items()
        }
        importances = {
            key: global_feature_importance(engine, self.frame, self.schema, sample_size=50)
            for key, engine in self.engines.items()
        }
        notes = explanation_stability_notes(
            explanations["baseline"],
            explanations["challenger"],
            importances["baseline"],
            importances["challenger"],
            external_customer=True,
        )
        self.assertTrue(any("drifted external benchmark" in note for note in notes))
        self.assertTrue(any("not what would happen" in note for note in notes))


if __name__ == "__main__":
    unittest.main()
