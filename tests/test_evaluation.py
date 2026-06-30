import unittest

import numpy as np
import pandas as pd

from src.insightflow.evaluation import (
    encode_binary_target,
    evaluate_probabilities,
    select_cost_sensitive_threshold,
    threshold_tradeoffs,
)


class EvaluationTests(unittest.TestCase):
    def test_encodes_selected_positive_class(self):
        encoded = encode_binary_target(pd.Series(["stay", "leave", "stay"]), "leave")
        np.testing.assert_array_equal(encoded, [0, 1, 0])

    def test_metrics_and_confusion_matrix(self):
        result = evaluate_probabilities([0, 0, 1, 1], [0.1, 0.8, 0.7, 0.9], threshold=0.5)
        self.assertAlmostEqual(result.metrics.accuracy, 0.75)
        np.testing.assert_array_equal(result.metrics.confusion_matrix, [[1, 1], [0, 2]])
        self.assertGreaterEqual(result.metrics.brier_score, 0)
        self.assertGreaterEqual(result.metrics.expected_calibration_error, 0)

    def test_higher_threshold_changes_error_tradeoff(self):
        y = [0, 0, 1, 1]
        probability = [0.2, 0.6, 0.55, 0.9]
        table = threshold_tradeoffs(y, probability, thresholds=[0.5, 0.7])
        low, high = table.iloc[0], table.iloc[1]
        self.assertGreater(low["false_positives"], high["false_positives"])
        self.assertLess(low["false_negatives"], high["false_negatives"])

    def test_high_false_negative_cost_selects_no_higher_threshold(self):
        y = [0, 0, 0, 1, 1, 1]
        probability = [0.1, 0.25, 0.45, 0.35, 0.55, 0.8]
        balanced, _ = select_cost_sensitive_threshold(
            y, probability, false_positive_cost=1, false_negative_cost=1
        )
        recall_focused, _ = select_cost_sensitive_threshold(
            y, probability, false_positive_cost=1, false_negative_cost=10
        )
        self.assertLessEqual(recall_focused, balanced)

    def test_rejects_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            evaluate_probabilities([0, 1], [0.2, 1.2])


if __name__ == "__main__":
    unittest.main()
