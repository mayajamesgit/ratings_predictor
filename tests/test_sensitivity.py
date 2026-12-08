import unittest

import pandas as pd

from src.examples import build_examples
from src.filters import filter_examples
from src.sensitivity import evaluate_five_plus, temporal_partition


def dated_seasons(shows):
    rows = [
        (show, number, 7.0, 10, start, end)
        for show, years in shows.items()
        for number, (start, end) in enumerate(years, start=1)
    ]
    return pd.DataFrame(rows, columns=[
        "series_id", "season", "mean_rating", "n_episodes", "start_year", "end_year",
    ])


class SensitivityTests(unittest.TestCase):
    def test_temporal_partition_uses_target_and_history_airing_years(self):
        seasons = dated_seasons({
            "A": [(2016, 2016), (2017, 2017), (2018, 2018), (2019, 2020), (2020, 2020),
                  (2025, 2026)],
            "B": [(2015, None), (2017, 2017), (2018, 2018)],
            "C": [(2016, 2016), (2018, 2022), (2021, 2021)],
        })
        train, test, excluded = temporal_partition(build_examples(seasons), seasons, 2020)

        self.assertEqual(train[["series_id", "target_season"]].values.tolist(), [["A", 3]])
        self.assertEqual(test[["series_id", "target_season"]].values.tolist(), [["A", 5]])
        self.assertEqual(excluded, {
            "missing_target_or_history_year": 1,
            "inconsistent_airing_order": 1,
            "target_ends_in_recent_year": 1,
            "crosses_cutoff": 1,
        })

    def test_five_plus_keeps_early_forecasts_and_excludes_a_recent_fifth_season(self):
        seasons = dated_seasons({
            "A": [(year, year) for year in range(2016, 2021)],
            "B": [(year, year) for year in [2022, 2023, 2024, 2025, 2026]],
        })
        examples = filter_examples(build_examples(seasons), seasons, verbose=False)
        split = pd.DataFrame({"series_id": ["A", "B"], "split": ["test", "test"]})
        m1_predictions = examples[["series_id", "target_season", "target_rating"]].assign(
            m1_prediction=7.1,
        )

        scores = evaluate_five_plus(examples, seasons, split, m1_predictions)
        self.assertEqual(scores["full_test"]["examples"], 5)
        self.assertEqual(scores["five_plus_test"]["series"], 1)
        self.assertEqual(scores["five_plus_test"]["examples"], 3)
        self.assertAlmostEqual(scores["five_plus_test"]["m1"]["mae"], 0.1)
        with self.assertRaisesRegex(ValueError, "match the filtered test forecast keys"):
            evaluate_five_plus(examples, seasons, split, m1_predictions.iloc[:-1])
