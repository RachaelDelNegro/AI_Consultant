import unittest

import pandas as pd

from src.insightflow.data_cleaning import (
    clean_dataset,
    is_numeric_like,
    normalize_column_name,
    normalize_columns,
)
from src.insightflow.schema import SchemaMapping


class DataCleaningTests(unittest.TestCase):
    def setUp(self):
        self.schema = SchemaMapping(
            target="churn",
            id_column="customer_id",
            protected_attributes=("gender",),
            numeric_features=("age",),
            categorical_features=("plan",),
        )

    def test_normalizes_headers(self):
        self.assertEqual(normalize_column_name(" Usage Frequency "), "usage_frequency")
        self.assertEqual(normalize_column_name("Total-Spend ($)"), "total_spend")
        self.assertEqual(normalize_column_name("CustomerID"), "customer_id")

    def test_rejects_header_collisions(self):
        with self.assertRaises(ValueError):
            normalize_columns(pd.DataFrame(columns=["Total Spend", "total-spend"]))

    def test_detects_whitespace_padded_numeric_text(self):
        self.assertTrue(is_numeric_like(pd.Series([" 10", "20 ", None])))
        self.assertFalse(is_numeric_like(pd.Series(["Basic", "Premium", None])))

    def test_cleans_values_and_blank_rows_without_coercing_id(self):
        frame = pd.DataFrame(
            {
                "Customer ID": [" A-01 ", None],
                "Age": ["42", None],
                "Gender": [" Female ", None],
                "Plan": [" Premium ", None],
                "Churn": [1, None],
            }
        )
        result = clean_dataset(frame, self.schema)
        self.assertEqual(len(result.data), 1)
        self.assertEqual(result.blank_rows_removed, 1)
        self.assertEqual(result.data.loc[0, "customer_id"], "A-01")
        self.assertEqual(result.data.loc[0, "plan"], "Premium")
        self.assertEqual(result.data.loc[0, "age"], 42)

    def test_reports_failed_numeric_coercion(self):
        frame = pd.DataFrame(
            {"customer_id": [1], "age": ["unknown"], "gender": ["F"], "plan": ["A"], "churn": [1]}
        )
        result = clean_dataset(frame, self.schema, columns_already_normalized=True)
        self.assertEqual(result.numeric_coercion_failures, {"age": 1})
        self.assertTrue(pd.isna(result.data.loc[0, "age"]))


if __name__ == "__main__":
    unittest.main()
