"""Build next-season rating examples, split series, and evaluate M0."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.filters import filter_examples
from src.paths import PROCESSED_DIR


DEFAULT_SEED = 42
SPLITS = ("train", "validation", "test")
EXAMPLE_KEY = ["series_id", "target_season"]
TARGET_METADATA = {
    "start_year": "target_start_year",
    "end_year": "target_end_year",
}


def build_examples(season_table: pd.DataFrame) -> pd.DataFrame:
    """Use the contiguous rated history starting at season 1 for each series."""
    required = ["series_id", "season", "mean_rating"]
    missing = set(required).difference(season_table.columns)
    if missing:
        raise ValueError(f"Missing season table columns: {', '.join(sorted(missing))}")

    metadata = {
        source: target
        for source, target in TARGET_METADATA.items()
        if source in season_table.columns
    }
    seasons = season_table.loc[:, required + list(metadata)].copy()
    seasons["season"] = pd.to_numeric(seasons["season"])
    seasons = seasons.loc[seasons["season"].gt(0)].copy()
    numbers = seasons["season"].to_numpy(dtype=float)
    if not np.isfinite(numbers).all() or (numbers % 1 != 0).any():
        raise ValueError("Regular season numbers must be finite integers")
    seasons["season"] = seasons["season"].astype(int)
    seasons["series_id"] = _series_ids(seasons["series_id"])
    seasons["mean_rating"] = pd.to_numeric(seasons["mean_rating"])
    ratings = seasons["mean_rating"].dropna()
    if not ratings.between(1, 10).all():
        raise ValueError("Season ratings must be between 1 and 10")

    duplicate = seasons.duplicated(["series_id", "season"], keep=False)
    if duplicate.any():
        row = seasons.loc[duplicate].iloc[0]
        raise ValueError(f"Duplicate season {row['season']} for {row['series_id']}")

    columns = [
        "series_id", "history_end_season", "target_season",
        "history_ratings", "last_rating", "target_rating", *metadata.values(),
    ]
    records = []
    seasons = seasons.sort_values(["series_id", "season"])
    for series_id, series in seasons.groupby("series_id", sort=False):
        history = []
        for expected_season, row in enumerate(series.itertuples(index=False), start=1):
            if row.season != expected_season or pd.isna(row.mean_rating):
                break
            rating = float(row.mean_rating)
            if expected_season >= 3:
                record = {
                    "series_id": series_id,
                    "history_end_season": expected_season - 1,
                    "target_season": expected_season,
                    "history_ratings": tuple(history),
                    "last_rating": history[-1],
                    "target_rating": rating,
                }
                record.update({target: getattr(row, source) for source, target in metadata.items()})
                records.append(record)
            history.append(rating)

    return pd.DataFrame.from_records(records, columns=columns)


def _series_ids(values) -> pd.Series:
    ids = pd.Series(values, dtype="string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError("Series IDs must be present")
    return ids


def make_series_split(series_ids, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Assign the supplied cohort approximately 70/15/15 by distinct series."""
    ids = np.sort(_series_ids(series_ids).unique().to_numpy(dtype=str))
    if len(ids) < 3:
        raise ValueError("At least three distinct series are required for a three-way split")

    holdout_count = min(len(ids) - 1, max(2, ceil(0.30 * len(ids))))
    outer = GroupShuffleSplit(n_splits=1, test_size=holdout_count, random_state=seed)
    _, held_out = next(outer.split(ids, groups=ids))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    validation, test = next(inner.split(ids[held_out], groups=ids[held_out]))

    assignments = pd.DataFrame({"series_id": ids, "split": "train"})
    assignments.loc[held_out[validation], "split"] = "validation"
    assignments.loc[held_out[test], "split"] = "test"
    return assignments


def predict_m0(examples: pd.DataFrame) -> pd.Series:
    """Predict the last observed season rating for every example."""
    return examples["last_rating"].rename("m0_prediction")


def regression_metrics(actual, predicted) -> dict[str, float]:
    """Return example-level MAE and RMSE in IMDb rating points."""
    if isinstance(actual, pd.Series) and isinstance(predicted, pd.Series):
        if not actual.index.equals(predicted.index):
            raise ValueError("Actual and predicted Series must have identical row indexes")

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Metrics require equally sized, nonempty one-dimensional inputs")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted ratings must be finite")

    errors = actual - predicted
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
    }


def _validate_assignments(assignments: pd.DataFrame) -> pd.DataFrame:
    if not {"series_id", "split"}.issubset(assignments.columns):
        raise ValueError("A shared split needs series_id and split columns")
    assignments = assignments.loc[:, ["series_id", "split"]].copy()
    assignments["series_id"] = _series_ids(assignments["series_id"])
    if not assignments["series_id"].is_unique:
        raise ValueError("The shared split must assign each series exactly once")
    if not assignments["split"].isin(SPLITS).all():
        raise ValueError(f"Split values must be one of {SPLITS}")
    present_splits = set(assignments["split"])
    missing_splits = [split for split in SPLITS if split not in present_splits]
    if missing_splits:
        raise ValueError(f"Missing partitions in shared split: {', '.join(missing_splits)}")
    return assignments.sort_values("series_id", ignore_index=True)


def evaluate_m0(examples: pd.DataFrame, assignments: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Evaluate the baseline with a shared series assignment."""
    assignments = _validate_assignments(assignments)

    predictions = examples.loc[:, EXAMPLE_KEY + ["target_rating"]].copy()
    predictions["m0_prediction"] = predict_m0(examples)
    predictions = predictions.merge(
        assignments, on="series_id", how="left", validate="many_to_one",
    )
    if predictions["split"].isna().any():
        missing = predictions.loc[predictions["split"].isna(), "series_id"].unique()
        raise ValueError(f"Split assignment missing for series: {', '.join(missing[:5])}")

    results = {}
    for split in SPLITS:
        rows = predictions.loc[predictions["split"].eq(split)]
        if rows.empty:
            raise ValueError(f"No eligible forecasting examples in the {split} split")
        results[split] = {
            "assigned_series": int(assignments["split"].eq(split).sum()),
            "evaluated_series": int(rows["series_id"].nunique()),
            "examples": len(rows),
            **regression_metrics(rows["target_rating"], rows["m0_prediction"]),
        }
    return predictions, results


def _save_split(path: Path, contents: bytes, *, original: bytes | None, regenerate: bool) -> None:
    changed = "The saved split changed during this run. Run again with the current split."
    if original == contents and not regenerate:
        if path.read_bytes() != original:
            raise ValueError(changed)
        return

    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        staged.write_bytes(contents)
        if regenerate:
            staged.replace(path)
            return
        if original is not None:
            if path.read_bytes() != original:
                raise ValueError(changed)
            staged.replace(path)
            return
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.read_bytes() != contents:
                raise ValueError("The output directory already contains a different shared split")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("season_csv", type=Path, nargs="?",
                        default=PROCESSED_DIR / "seasons.csv")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--seed", type=int, help=f"Seed for a new split (default: {DEFAULT_SEED})")
    split_options = parser.add_mutually_exclusive_group()
    split_options.add_argument("--series-split", type=Path, help="Reuse a shared assignment CSV")
    split_options.add_argument("--regenerate-split", action="store_true",
                               help="Replace the saved split with a new assignment")
    args = parser.parse_args()

    table = pd.read_csv(args.season_csv, dtype={"series_id": "string"}, na_values=[r"\N"])
    missing = {"n_episodes", "start_year"}.difference(table.columns)
    if missing:
        parser.error(f"Missing season columns for the shared filters: {', '.join(sorted(missing))}")
    examples = filter_examples(build_examples(table), table, verbose=False)
    if examples.empty:
        parser.error("The season table produced no eligible forecasting examples")

    # The season table defines the cohort, even for series without a regression target.
    cohort = _series_ids(table["series_id"])
    split_path = args.output_dir / "series_split.csv"
    try:
        original_split = split_path.read_bytes()
    except FileNotFoundError:
        original_split = None
    except OSError as error:
        parser.error(str(error))
    split_source = args.series_split
    if split_source is None and original_split is not None and not args.regenerate_split:
        split_source = split_path

    seed = None
    try:
        if split_source is None:
            seed = args.seed if args.seed is not None else DEFAULT_SEED
            assignments = make_series_split(cohort, seed=seed)
        else:
            if args.seed is not None:
                parser.error("--seed applies only when generating a split")
            assignments = _validate_assignments(pd.read_csv(split_source, dtype={"series_id": "string"}))
            unassigned = cohort.loc[~cohort.isin(assignments["series_id"])]
            if not unassigned.empty:
                raise ValueError(f"Series missing from shared split: {', '.join(unassigned.unique()[:5])}")
            if split_path.exists() and split_source.resolve() != split_path.resolve():
                saved = _validate_assignments(pd.read_csv(split_path, dtype={"series_id": "string"}))
                if not saved.equals(assignments):
                    raise ValueError("A different shared split already exists in the output directory")
        predictions, results = evaluate_m0(examples, assignments)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    split_bytes = assignments.to_csv(index=False, lineterminator="\n").encode("utf-8")
    report = {
        "season_csv": args.season_csv.name,
        "season_csv_sha256": hashlib.sha256(args.season_csv.read_bytes()).hexdigest(),
        "series_split_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "seed": seed,
        "splits": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        _save_split(split_path, split_bytes, original=original_split, regenerate=args.regenerate_split)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    predictions.to_csv(args.output_dir / "m0_predictions.csv", index=False)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    (args.output_dir / "m0_metrics.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
