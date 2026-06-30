import unittest

import pandas as pd

from src.insightflow.drift import calculate_drift
from src.insightflow.schema import SchemaMapping


class DriftTests(unittest.TestCase):
    def test_detects_numeric_and_categorical_drift(self):
        schema = SchemaMapping(
            target="churn", numeric_features=("age",), categorical_features=("plan",)
        )
        train = pd.DataFrame({"age": [20, 21, 22, 23], "plan": ["A"] * 4})
        test = pd.DataFrame({"age": [50, 51, 52, 53], "plan": ["B"] * 4})
        results = {result.feature: result for result in calculate_drift(train, test, schema)}
        self.assertTrue(results["age"].warning)
        self.assertTrue(results["plan"].warning)

    def test_detects_target_rate_drift_when_test_is_labeled(self):
        schema = SchemaMapping(target="churn", numeric_features=("age",), positive_target=1)
        train = pd.DataFrame({"age": range(20), "churn": [0] * 10 + [1] * 10})
        test = pd.DataFrame({"age": range(20), "churn": [0] * 19 + [1]})
        results = {result.feature: result for result in calculate_drift(train, test, schema)}
        self.assertTrue(results["churn"].warning)


if __name__ == "__main__":
    unittest.main()
