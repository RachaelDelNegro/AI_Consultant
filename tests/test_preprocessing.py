import unittest

import numpy as np
import pandas as pd

from src.insightflow.preprocessing import build_preprocessor
from src.insightflow.schema import SchemaMapping


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.schema = SchemaMapping(
            target="churn",
            id_column="customer_id",
            protected_attributes=("gender",),
            numeric_features=("age",),
            categorical_features=("plan",),
        )

    def test_imputes_and_encodes(self):
        train = pd.DataFrame({"age": [20.0, np.nan, 40.0], "plan": ["A", "B", None]})
        transformed = build_preprocessor(self.schema).fit_transform(train)
        self.assertEqual(transformed.shape[0], 3)
        self.assertTrue(np.isfinite(transformed).all())

    def test_unknown_category_is_safe(self):
        train = pd.DataFrame({"age": [20.0, 40.0], "plan": ["A", "B"]})
        test = pd.DataFrame({"age": [30.0], "plan": ["NEW"]})
        preprocessor = build_preprocessor(self.schema).fit(train)
        transformed = preprocessor.transform(test)
        self.assertEqual(transformed.shape[0], 1)
        self.assertTrue(np.isfinite(transformed).all())

    def test_excludes_id_protected_and_target(self):
        frame = pd.DataFrame(
            {
                "customer_id": [1, 2],
                "gender": ["F", "M"],
                "age": [20, 40],
                "plan": ["A", "B"],
                "churn": [0, 1],
            }
        )
        preprocessor = build_preprocessor(self.schema).fit(frame)
        names = set(preprocessor.get_feature_names_out())
        self.assertNotIn("customer_id", names)
        self.assertNotIn("gender_F", names)
        self.assertNotIn("churn", names)


if __name__ == "__main__":
    unittest.main()
