import unittest

import pandas as pd

from src.examples import build_examples
from src.rating_features import rating_features


class RatingFeaturesTest(unittest.TestCase):
    def test_history_only_and_row_alignment(self):
        seasons = pd.DataFrame({
            "series_id": ["A"] * 5, "season": [1, 2, 3, 4, 5],
            "mean_rating": [5, 9, 7, 6, 10],
        })
        examples = build_examples(seasons).iloc[[2, 0]].copy()
        expected = pd.DataFrame(
            [[6, 6.75, 0.1, -1, 5, 9], [9, 7, 4, 4, 5, 9]],
            columns=["last_rating", "mean_rating", "rating_trend", "rating_change",
                     "min_rating", "max_rating"],
            index=examples.index, dtype=float,
        )
        pd.testing.assert_frame_equal(rating_features(examples), expected)
        examples["target_rating"] = 1.0
        pd.testing.assert_frame_equal(rating_features(examples), expected)
        pd.testing.assert_frame_equal(rating_features(examples.iloc[:0]), expected.iloc[:0])
