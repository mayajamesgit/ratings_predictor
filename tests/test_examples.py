import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.examples import (
    _save_split, build_examples, evaluate_m0, make_series_split, predict_m0, regression_metrics,
)


def season_table(rows):
    return pd.DataFrame(rows, columns=["series_id", "season", "mean_rating"])


class ExampleTests(unittest.TestCase):
    def test_forecast_history_and_baseline(self):
        table = season_table([
            ("A", 4, 7.8), ("A", 0, 9.5), ("A", 2, 7.4), ("A", None, 9.0),
            ("A", 3, 7.2), ("A", 1, 7.0), ("B", 2, 6.2), ("B", 1, 6.1),
        ])
        table["start_year"] = [2024, None, 2022, None, 2023, 2021, 2022, 2021]
        table["end_year"] = [2025, None, 2022, None, 2023, 2021, 2022, 2021]
        examples = build_examples(table)

        self.assertEqual(examples["series_id"].tolist(), ["A", "A"])
        self.assertEqual(examples["history_end_season"].tolist(), [2, 3])
        self.assertEqual(examples["target_season"].tolist(), [3, 4])
        self.assertEqual(examples["history_ratings"].tolist(), [(7.0, 7.4), (7.0, 7.4, 7.2)])
        self.assertEqual(examples["target_start_year"].tolist(), [2023, 2024])
        self.assertEqual(examples["target_end_year"].tolist(), [2023, 2025])
        predictions = predict_m0(examples)
        self.assertEqual(predictions.tolist(), [7.4, 7.2])
        metrics = regression_metrics(examples["target_rating"], predictions)
        self.assertAlmostEqual(metrics["mae"], 0.4)
        self.assertAlmostEqual(metrics["rmse"], 0.4472135955)

        table.loc[table["season"].eq(4), "mean_rating"] = 8.1
        changed = build_examples(table)
        pd.testing.assert_frame_equal(
            examples.drop(columns="target_rating"), changed.drop(columns="target_rating"),
        )
        self.assertEqual(changed["target_rating"].tolist(), [7.2, 8.1])

    def test_keep_early_examples_before_a_gap(self):
        table = season_table([
            ("A", 1, 7), ("A", 2, 7), ("A", 3, 7), ("A", 5, 7),
            ("B", 1, 7), ("B", 2, 7), ("B", 4, 7),
            ("C", 1, 7), ("C", 2, 7), ("C", 3, None), ("C", 4, 7),
        ])

        examples = build_examples(table)
        self.assertEqual(list(zip(examples["series_id"], examples["target_season"])), [("A", 3)])

    def test_duplicates_are_rejected_after_number_conversion(self):
        table = season_table([("A", 1, 7), ("A", "1", 7)])
        with self.assertRaisesRegex(ValueError, "Duplicate season 1 for A"):
            build_examples(table)

    def test_split_is_stable_and_assigns_each_show_once(self):
        shows = [f"tt{number:03}" for number in range(20)]
        assignments = make_series_split(shows + shows)
        pd.testing.assert_frame_equal(assignments, make_series_split(shows[::-1]))
        self.assertTrue(assignments["series_id"].is_unique)
        self.assertEqual(set(assignments["series_id"]), set(shows))
        self.assertEqual(assignments["split"].value_counts().to_dict(), {
            "train": 14, "validation": 3, "test": 3,
        })
        self.assertEqual(set(make_series_split(shows[:3])["split"]), {"train", "validation", "test"})

    def test_evaluation_requires_one_assignment_per_series(self):
        examples = build_examples(season_table([("A", 1, 7), ("A", 2, 7), ("A", 3, 8)]))
        unassigned = pd.DataFrame({
            "series_id": ["B", "C", "D"], "split": ["train", "validation", "test"],
        })
        with self.assertRaisesRegex(ValueError, "assignment missing for series: A"):
            evaluate_m0(examples, unassigned)
        duplicate = pd.DataFrame({"series_id": ["A", "A"], "split": ["train", "test"]})
        with self.assertRaisesRegex(ValueError, "each series exactly once"):
            evaluate_m0(examples, duplicate)

    def test_evaluation_requires_each_partition_to_have_forecasts(self):
        examples = build_examples(season_table([("A", 1, 7), ("A", 2, 7), ("A", 3, 8)]))
        assignments = pd.DataFrame({"series_id": ["A", "B", "C"], "split": ["train"] * 3})
        with self.assertRaisesRegex(ValueError, "Missing partitions in shared split: validation, test"):
            evaluate_m0(examples, assignments)
        assignments["split"] = ["train", "validation", "test"]
        with self.assertRaisesRegex(ValueError, "No eligible forecasting examples in the validation split"):
            evaluate_m0(examples, assignments)

    def test_metrics_reject_misaligned_predictions(self):
        with self.assertRaisesRegex(ValueError, "identical row indexes"):
            regression_metrics(pd.Series([7, 8]), pd.Series([8, 7], index=[1, 0]))
        with self.assertRaisesRegex(ValueError, "must be finite"):
            regression_metrics([7, 8], [7, float("nan")])

    def test_csv_command_writes_reusable_assignments_and_metrics(self):
        table = season_table([
            (show, number, rating)
            for show in ["tt001", "tt002", "tt003"]
            for number, rating in enumerate([7.0, 7.4, 7.2, 7.8], start=1)
        ]).assign(n_episodes=10, start_year=2019)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "seasons.csv"
            table.to_csv(source, index=False)
            command = [sys.executable, "-m", "src.examples", str(source)]
            subprocess.run(command + ["--output-dir", str(root / "first")],
                           check=True, capture_output=True)
            split = root / "first" / "series_split.csv"
            imported = pd.read_csv(split)
            imported["series_id"] = imported["series_id"] + " "
            external = root / "external.csv"
            imported.to_csv(external, index=False)
            subprocess.run(command + [
                "--output-dir", str(root / "second"), "--series-split", str(external),
            ], check=True, capture_output=True)

            scores = json.loads((root / "first" / "m0_metrics.json").read_text())
            self.assertEqual(scores["seed"], 42)
            for result in scores["splits"].values():
                self.assertEqual(result["examples"], 2)
                self.assertEqual(result["evaluated_series"], 1)
                self.assertAlmostEqual(result["mae"], 0.4)
                self.assertAlmostEqual(result["rmse"], 0.4472135955)
            for filename in ("series_split.csv", "m0_predictions.csv"):
                self.assertEqual((root / "first" / filename).read_bytes(),
                                 (root / "second" / filename).read_bytes())

            imported["split"] = imported["split"].map({
                "train": "test", "validation": "train", "test": "validation",
            })
            imported.to_csv(external, index=False)
            saved = split.read_bytes()
            conflict = subprocess.run(command + [
                "--output-dir", str(root / "first"), "--series-split", str(external),
            ], capture_output=True, text=True)
            self.assertEqual(conflict.returncode, 2)
            self.assertIn("A different shared split already exists", conflict.stderr)
            self.assertEqual(split.read_bytes(), saved)

    def test_rerun_reuses_saved_split_and_requires_explicit_regeneration(self):
        table = season_table([
            (f"tt{show:03}", season, 7)
            for show in range(21)
            for season in (1, 2, 3)
        ]).assign(n_episodes=10, start_year=2019)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "seasons.csv"
            output = root / "results"
            table.iloc[:-3].to_csv(source, index=False)
            command = [sys.executable, "-m", "src.examples", str(source), "--output-dir", str(output)]
            subprocess.run(command, check=True, capture_output=True)
            split = output / "series_split.csv"
            saved = split.read_bytes()
            saved_mtime = split.stat().st_mtime_ns
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(split.read_bytes(), saved)
            self.assertEqual(split.stat().st_mtime_ns, saved_mtime)
            table.to_csv(source, index=False)

            rerun = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(rerun.returncode, 2)
            self.assertIn("Series missing from shared split: tt020", rerun.stderr)
            self.assertEqual(split.read_bytes(), saved)

            subprocess.run(command + ["--regenerate-split"], check=True, capture_output=True)
            self.assertEqual(set(pd.read_csv(split)["series_id"]), set(table["series_id"]))

    def test_m0_command_uses_the_shared_forecast_filters(self):
        shows = ["tt001", "tt002", "tt003", "tt004"]
        table = season_table([
            (show, season, 7.0)
            for show in shows
            for season in (1, 2, 3, 4)
        ]).assign(n_episodes=10, start_year=2019)
        table.loc[table["series_id"].eq("tt004") & table["season"].eq(1), "n_episodes"] = 51
        table.loc[table["series_id"].eq("tt003") & table["season"].eq(4), "start_year"] = 2026
        split = pd.DataFrame({
            "series_id": shows, "split": ["train", "validation", "test", "test"],
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table.to_csv(root / "seasons.csv", index=False)
            split.to_csv(root / "shared.csv", index=False)
            subprocess.run([
                sys.executable, "-m", "src.examples", str(root / "seasons.csv"),
                "--series-split", str(root / "shared.csv"), "--output-dir", str(root),
            ], check=True, capture_output=True)
            predictions = pd.read_csv(root / "m0_predictions.csv")
            self.assertEqual(len(predictions), 5)
            self.assertEqual(predictions.loc[predictions["split"].eq("test"),
                                             ["series_id", "target_season"]].values.tolist(),
                             [["tt003", 3]])
            pd.testing.assert_frame_equal(pd.read_csv(root / "series_split.csv"), split)

    def test_stale_rerun_cannot_restore_replaced_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = Path(tmp) / "series_split.csv"
            initial = b"series_id,split\ntt001,train\n"
            replacement = b"series_id,split\ntt001,test\n"
            _save_split(split, initial, original=None, regenerate=False)
            _save_split(split, replacement, original=initial, regenerate=True)
            with self.assertRaisesRegex(ValueError, "saved split changed during this run"):
                _save_split(split, initial, original=initial, regenerate=False)
            self.assertEqual(split.read_bytes(), replacement)


if __name__ == "__main__":
    unittest.main()
