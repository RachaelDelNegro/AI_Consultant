import unittest

import pandas as pd

from src.insightflow.data_cleaning import clean_dataset
from src.insightflow.schema import SchemaMapping
from src.insightflow.validation import validate_dataset


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.schema = SchemaMapping(
            target="churn",
            id_column="customer_id",
            numeric_features=("age", "spend"),
            categorical_features=("plan",),
            positive_target=1,
        )

    def make_frame(self):
        return pd.DataFrame(
            {
                "customer_id": [1, 2, 3, 4],
                "age": [20, 30, 40, 50],
                "spend": [100, 200, 300, 400],
                "plan": ["A", "B", "A", "B"],
                "churn": [0, 1, 0, 1],
            }
        )

    def codes(self, frame):
        result = clean_dataset(frame, self.schema, columns_already_normalized=True)
        return {issue.code for issue in validate_dataset(result, self.schema).issues}

    def test_valid_binary_dataset(self):
        result = clean_dataset(self.make_frame(), self.schema, columns_already_normalized=True)
        report = validate_dataset(result, self.schema)
        self.assertTrue(report.is_valid)
        self.assertIn("target_balance", {issue.code for issue in report.issues})

    def test_duplicate_ids_are_errors(self):
        frame = self.make_frame()
        frame.loc[1, "customer_id"] = 1
        result = clean_dataset(frame, self.schema, columns_already_normalized=True)
        report = validate_dataset(result, self.schema)
        self.assertFalse(report.is_valid)
        self.assertIn("duplicate_ids", {issue.code for issue in report.errors})

    def test_non_binary_target_is_error(self):
        frame = self.make_frame()
        frame["churn"] = [0, 1, 2, 0]
        self.assertIn("non_binary_target", self.codes(frame))

    def test_missing_values_are_reported(self):
        frame = self.make_frame()
        frame.loc[0, "plan"] = None
        self.assertIn("missing_values", self.codes(frame))

    def test_target_copy_is_leakage_error(self):
        frame = self.make_frame()
        frame["spend"] = frame["churn"]
        self.assertIn("target_copy", self.codes(frame))

    def test_identifier_like_feature_is_warning(self):
        frame = pd.concat([self.make_frame()] * 30, ignore_index=True)
        frame["customer_id"] = range(len(frame))
        frame["spend"] = range(len(frame))
        self.assertIn("identifier_like_feature", self.codes(frame))

    def test_near_deterministic_category_is_warning(self):
        frame = pd.concat([self.make_frame()] * 20, ignore_index=True)
        frame["customer_id"] = range(len(frame))
        frame["plan"] = ["always_churn" if value else "never_churn" for value in frame["churn"]]
        self.assertIn("near_deterministic_category", self.codes(frame))


if __name__ == "__main__":
    unittest.main()
