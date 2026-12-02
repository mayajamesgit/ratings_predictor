# Tests for src/evaluation.py (paired bootstrap, file comparison, ablation).
# run from the project folder: python3 -m unittest discover -s tests

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import compare_files, paired_bootstrap, run_ablation


def predictions(n_series=40, per_series=4, seed=0):
    # fake test-set predictions: model A is off by exactly 0.5, model B by about 0.1
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_series):
        for t in range(3, 3 + per_series):
            y = rng.uniform(6, 9)
            rows.append({"series_id": f"tt{s:03}", "target_season": t, "target_rating": y,
                         "a": y + rng.choice([-1, 1]) * 0.5, "b": y + rng.normal(0, 0.1)})
    return pd.DataFrame(rows)


class BootstrapTests(unittest.TestCase):
    def test_identical_models_have_no_difference(self):
        df = predictions()
        df["b"] = df["a"]
        result = paired_bootstrap(df, "a", "b", rounds=200)
        self.assertEqual(result["diff"], 0)
        self.assertEqual((result["ci_low"], result["ci_high"]), (0, 0))
        self.assertEqual(result["p_value"], 1.0)

    def test_clearly_better_model_is_detected(self):
        result = paired_bootstrap(predictions(), "a", "b", rounds=500)
        self.assertAlmostEqual(result["mae_a"], 0.5)
        self.assertLess(result["diff"], -0.3)
        self.assertLess(result["ci_high"], 0)   # the interval excludes 0
        self.assertLess(result["p_value"], 0.01)

    def test_counts_series_not_examples(self):
        result = paired_bootstrap(predictions(n_series=10, per_series=5), "a", "b", rounds=50)
        self.assertEqual((result["series"], result["examples"]), (10, 50))

    def test_same_seed_gives_same_interval(self):
        # shuffling the rows must not change the result
        df = predictions()
        first = paired_bootstrap(df, "a", "b", rounds=300, seed=7)
        second = paired_bootstrap(df.sample(frac=1, random_state=1), "a", "b", rounds=300, seed=7)
        self.assertAlmostEqual(first["ci_low"], second["ci_low"])
        self.assertAlmostEqual(first["ci_high"], second["ci_high"])

    def test_missing_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing columns: c"):
            paired_bootstrap(predictions(), "a", "c")


class CompareFilesTests(unittest.TestCase):
    def test_rows_are_matched_by_key_and_split(self):
        df = predictions(n_series=30)
        split = pd.DataFrame({"series_id": sorted(df["series_id"].unique())})
        split["split"] = ["test"] * 10 + ["train"] * 20
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            df.drop(columns="b").to_csv(root / "a.csv", index=False)
            # model B's file is shuffled and has no target column, so rows must match by key
            df.drop(columns=["a", "target_rating"]).sample(frac=1, random_state=2) \
              .to_csv(root / "b.csv", index=False)
            split.to_csv(root / "split.csv", index=False)
            result = compare_files(root / "a.csv", "a", root / "b.csv", "b",
                                   root / "split.csv", "test", rounds=200)
        self.assertEqual((result["series"], result["split"]), (10, "test"))
        self.assertLess(result["ci_high"], 0)


class AblationTests(unittest.TestCase):
    def test_useful_group_helps_and_noise_does_not(self):
        # the target depends on "useful" but not on "noise"
        rng = np.random.default_rng(3)
        n = 3000
        data = pd.DataFrame({
            "series_id": [f"tt{i // 3:04}" for i in range(n)],
            "last_rating": rng.uniform(5, 9, n),
            "useful": rng.normal(0, 1, n),
            "noise": rng.normal(0, 1, n),
        })
        data["target_rating"] = data["last_rating"] + 0.5 * data["useful"] + rng.normal(0, 0.1, n)
        data.loc[data.index % 7 == 0, "useful"] = np.nan   # missing values must be handled
        ids = data["series_id"].unique()
        split = pd.DataFrame({"series_id": ids,
                              "split": np.where(np.arange(len(ids)) % 5 == 0, "validation", "train")})

        table = run_ablation(data, ["last_rating"], {"useful": ["useful"], "noise": ["noise"]},
                             split, rounds=300).set_index("version")

        self.assertEqual(list(table.index), ["base", "+ useful", "+ noise", "all groups"])
        self.assertEqual(table.loc["base", "diff_vs_base"], 0)
        self.assertLess(table.loc["+ useful", "ci_high"], 0)      # clearly helps
        self.assertLess(table.loc["+ noise", "ci_low"], 0)        # interval spans 0
        self.assertGreater(table.loc["+ noise", "ci_high"], 0)
        self.assertEqual(table.loc["all groups", "n_features"], 3)

    def test_unknown_column_is_rejected(self):
        data = pd.DataFrame({"series_id": ["a"], "x": [1.0], "target_rating": [7.0]})
        split = pd.DataFrame({"series_id": ["a"], "split": ["train"]})
        with self.assertRaisesRegex(ValueError, "Group 'g' has columns not in the data"):
            run_ablation(data, ["x"], {"g": ["missing"]}, split)


if __name__ == "__main__":
    unittest.main()