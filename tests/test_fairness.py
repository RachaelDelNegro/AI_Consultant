import unittest

import numpy as np
import pandas as pd

from src.insightflow.fairness import (
    audit_attribute,
    band_age,
    calculate_disparities,
    calculate_group_metrics,
    generate_audit_warnings,
    responsible_ai_review_summary,
)


class FairnessAuditTests(unittest.TestCase):
    def setUp(self):
        self.groups = pd.Series(["A", "A", "B", "B"])
        self.y = np.array([0, 1, 0, 1])
        self.probability = np.array([0.6, 0.8, 0.2, 0.4])

    def test_age_banding_boundaries_and_invalid_values(self):
        ages = pd.Series([18, 24, 25, 34, 35, 44, 45, 54, 55, 90, None, "bad"])
        bands = band_age(ages).tolist()
        self.assertEqual(bands[:10], [
            "Under 25", "Under 25", "25–34", "25–34", "35–44", "35–44",
            "45–54", "45–54", "55 and over", "55 and over",
        ])
        self.assertEqual(bands[-2:], ["Missing or invalid", "Missing or invalid"])

    def test_group_metrics_are_correct(self):
        metrics = calculate_group_metrics(self.groups, self.y, self.probability, threshold=0.5)
        group_a = metrics.set_index("group").loc["A"]
        group_b = metrics.set_index("group").loc["B"]
        self.assertEqual(group_a["sample_size"], 2)
        self.assertAlmostEqual(group_a["actual_churn_rate"], 0.5)
        self.assertAlmostEqual(group_a["predicted_churn_rate"], 1.0)
        self.assertAlmostEqual(group_a["precision"], 0.5)
        self.assertAlmostEqual(group_a["recall"], 1.0)
        self.assertAlmostEqual(group_a["false_positive_rate"], 1.0)
        self.assertAlmostEqual(group_b["predicted_churn_rate"], 0.0)
        self.assertAlmostEqual(group_b["recall"], 0.0)
        self.assertAlmostEqual(group_b["false_negative_rate"], 1.0)
        self.assertAlmostEqual(group_a["calibration_gap"], 0.2)
        self.assertAlmostEqual(group_b["calibration_gap"], -0.2)

    def test_disparity_calculations_and_flags(self):
        metrics = calculate_group_metrics(self.groups, self.y, self.probability, threshold=0.5)
        disparities = {result.metric: result for result in calculate_disparities(metrics)}
        self.assertAlmostEqual(disparities["demographic_parity_difference"].value, 1.0)
        self.assertAlmostEqual(disparities["equal_opportunity_difference"].value, 1.0)
        self.assertAlmostEqual(disparities["false_positive_rate_difference"].value, 1.0)
        self.assertAlmostEqual(disparities["calibration_difference"].value, 0.4)
        self.assertTrue(all(result.flagged for result in disparities.values()))

    def test_warning_generation_for_small_groups_and_drift(self):
        metrics = calculate_group_metrics(self.groups, self.y, self.probability)
        warnings = generate_audit_warnings(metrics, min_group_size=3, external_drift=True)
        codes = {warning.code for warning in warnings}
        self.assertIn("small_groups", codes)
        self.assertIn("undefined_rates", codes)
        self.assertIn("group_calibration", codes)
        self.assertIn("external_drift", codes)

    def test_review_separates_protected_and_business_segments(self):
        protected = audit_attribute(
            "gender", "Gender", "protected", self.groups, self.y, self.probability,
            min_group_size=1,
        )
        business = audit_attribute(
            "plan", "Subscription Type", "business", self.groups, self.y, self.probability,
            min_group_size=1,
        )
        summary = " ".join(
            responsible_ai_review_summary(
                [protected], [business], external_drift=True, external_calibration_warning=True
            )
        )
        self.assertIn("commercial segments", summary)
        self.assertIn("not a conclusion", summary)
        self.assertIn("audit-only", summary)
        self.assertIn("poorly calibrated", summary)
        self.assertNotIn("Subscription Type is a protected", summary)

    def test_rejects_misaligned_inputs(self):
        with self.assertRaises(ValueError):
            calculate_group_metrics(pd.Series(["A"]), self.y, self.probability)


if __name__ == "__main__":
    unittest.main()
