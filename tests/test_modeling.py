import unittest

import numpy as np
import pandas as pd

from src.insightflow.evaluation import evaluate_probabilities
from src.insightflow.modeling import build_model_pipelines, fit_model_comparison
from src.insightflow.schema import SchemaMapping


class ModelingTests(unittest.TestCase):
    def setUp(self):
        self.schema = SchemaMapping(
            target="churn",
            id_column="customer_id",
            protected_attributes=("age", "gender"),
            numeric_features=("tenure", "spend"),
            categorical_features=("plan",),
            positive_target=1,
        )
        rows = 80
        rng = np.random.default_rng(42)
        tenure = rng.integers(1, 60, rows)
        spend = rng.normal(500, 100, rows)
        plan = np.where(np.arange(rows) % 2, "A", "B")
        churn = ((tenure < 25) | ((plan == "B") & (spend < 500))).astype(int)
        self.frame = pd.DataFrame(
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

    def test_builds_both_model_pipelines(self):
        pipelines = build_model_pipelines(self.schema, challenger_max_iter=5)
        self.assertEqual(set(pipelines), {"baseline", "challenger"})

    def test_cross_validation_and_external_evaluation(self):
        comparison = fit_model_comparison(
            self.frame,
            self.schema,
            external=self.frame.iloc[:20].copy(),
            folds=2,
            challenger_max_iter=10,
        )
        self.assertEqual(len(comparison.internal_target), len(self.frame))
        self.assertEqual(len(comparison.external_target), 20)
        for result in comparison.models.values():
            self.assertEqual(len(result.out_of_fold_probabilities), len(self.frame))
            self.assertEqual(len(result.fold_metrics), 2)
            self.assertEqual(len(result.external_probabilities), 20)
            metrics = evaluate_probabilities(
                comparison.internal_target, result.out_of_fold_probabilities
            ).metrics
            self.assertGreater(metrics.roc_auc, 0.5)

    def test_protected_and_id_fields_are_not_pipeline_inputs(self):
        comparison = fit_model_comparison(
            self.frame, self.schema, folds=2, challenger_max_iter=5
        )
        pipeline = comparison.models["baseline"].fitted_pipeline
        names = set(pipeline.named_steps["preprocessor"].get_feature_names_out())
        self.assertNotIn("customer_id", names)
        self.assertNotIn("age", names)
        self.assertNotIn("gender_F", names)


if __name__ == "__main__":
    unittest.main()
