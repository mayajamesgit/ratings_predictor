"""Evaluate M0 and M1 over time and on shows with five or more seasons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import SHARED_SPLIT, load_split
from src.examples import EXAMPLE_KEY, build_examples, predict_m0, regression_metrics
from src.filters import STILL_AIRING_YEAR, filter_examples
from src.m1 import M1_CANDIDATES
from src.m2 import tune
from src.paths import PROCESSED_DIR, ROOT
from src.rating_features import rating_features


DEFAULT_CUTOFF_YEAR = 2020


def temporal_partition(examples, seasons, cutoff_year):
    """Split dated forecasts by cutoff year after screening for incomplete targets."""
    years = seasons.loc[:, ["series_id", "season", "end_year"]].copy()
    years["series_id"] = years["series_id"].astype("string").str.strip()
    years["season"] = pd.to_numeric(years["season"])
    years["end_year"] = pd.to_numeric(years["end_year"], errors="coerce")
    years = years.loc[years["season"].gt(0)].sort_values(["series_id", "season"])
    running_end = years.groupby("series_id")["end_year"].cummax(skipna=False)
    years["history_end_year"] = running_end.groupby(years["series_id"]).shift()
    years = years.rename(columns={"season": "target_season"})
    dated = examples.merge(
        years[EXAMPLE_KEY + ["history_end_year"]], on=EXAMPLE_KEY, how="left", validate="one_to_one",
    )

    start = pd.to_numeric(dated["target_start_year"], errors="coerce")
    end = pd.to_numeric(dated["target_end_year"], errors="coerce")
    history_end = dated["history_end_year"]
    known = start.notna() & end.notna() & history_end.notna()
    valid_order = end.ge(start) & history_end.le(start)
    dated_in_order = known & valid_order
    valid = dated_in_order & end.lt(STILL_AIRING_YEAR)
    train = dated.loc[valid & end.lt(cutoff_year)]
    test = dated.loc[valid & start.ge(cutoff_year)]
    excluded = {
        "missing_target_or_history_year": int((~known).sum()),
        "inconsistent_airing_order": int((known & ~valid_order).sum()),
        "target_ends_in_recent_year": int((dated_in_order & end.ge(STILL_AIRING_YEAR)).sum()),
        "crosses_cutoff": int((valid & start.lt(cutoff_year) & end.ge(cutoff_year)).sum()),
    }
    return train, test, excluded


def _counts(rows):
    return {"series": int(rows["series_id"].nunique()), "examples": len(rows)}


def _scores(rows):
    return {
        **_counts(rows),
        "m0": regression_metrics(rows["target_rating"], predict_m0(rows)),
        "m1": regression_metrics(rows["target_rating"], rows["m1_prediction"]),
    }


def evaluate_temporal(examples, seasons, cutoff_year):
    train, test, excluded = temporal_partition(examples, seasons, cutoff_year)
    if train["series_id"].nunique() < 5 or test.empty:
        raise ValueError("Temporal evaluation needs five training series and at least one test example")

    train_features = rating_features(train)
    change = train["target_rating"] - train_features["last_rating"]
    candidates = []
    for name, factory, grid in M1_CANDIDATES:
        params, cv_mae = tune(factory, grid, train_features, change, train["series_id"])
        candidates.append((name, factory, params, cv_mae))
    name, factory, params, cv_mae = min(candidates, key=lambda candidate: candidate[3])
    model = factory(*params).fit(train_features, change)
    test_features = rating_features(test)
    prediction = test_features["last_rating"] + model.predict(test_features)

    return {
        "cutoff_year": cutoff_year,
        "latest_target_end_year": STILL_AIRING_YEAR - 1,
        "train": _counts(train),
        "test": _scores(test.assign(m1_prediction=prediction)),
        "series_in_both": len(set(train["series_id"]) & set(test["series_id"])),
        "excluded": excluded,
        "selected_m1": {"model": name, "params": list(params), "training_cv_mae": float(cv_mae)},
    }


def evaluate_five_plus(examples, seasons, split, m1_predictions):
    """Score the existing primary test predictions and their five-season subset."""
    assigned = examples.merge(split, how="left", on="series_id", validate="many_to_one")
    if not assigned["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Every eligible series needs a shared split assignment")
    test = assigned.loc[assigned["split"].eq("test")]
    m1_test = m1_predictions.loc[m1_predictions["series_id"].isin(test["series_id"])]
    paired = test.merge(m1_test, on=EXAMPLE_KEY, validate="one_to_one", suffixes=("", "_m1"))
    if len(paired) != len(test) or len(paired) != len(m1_test):
        raise ValueError("M1 prediction keys must match the filtered test forecast keys")
    if not np.allclose(paired["target_rating"], paired["target_rating_m1"], rtol=0, atol=1e-12):
        raise ValueError("M1 predictions must use the same season rating targets")

    season_number = pd.to_numeric(seasons["season"])
    start = pd.to_numeric(seasons["start_year"], errors="coerce")
    counted = seasons.loc[season_number.gt(0) & (start.lt(STILL_AIRING_YEAR) | start.isna())]
    season_counts = counted.groupby("series_id")["season"].nunique()
    five_plus = season_counts.index[season_counts.ge(5)]
    subset = paired.loc[paired["series_id"].isin(five_plus)]
    if subset.empty:
        raise ValueError("The test set has no forecasts for shows with at least five seasons")
    return {"full_test": _scores(paired), "five_plus_test": _scores(subset)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff-year", type=int, default=DEFAULT_CUTOFF_YEAR)
    parser.add_argument("--season-csv", type=Path, default=ROOT / "shared/seasons.csv")
    parser.add_argument("--series-split", type=Path, default=SHARED_SPLIT)
    parser.add_argument("--m1-predictions", type=Path, default=ROOT / "shared/m1_predictions.csv")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "sensitivity_metrics.json")
    args = parser.parse_args()

    seasons = pd.read_csv(args.season_csv, dtype={"series_id": "string"})
    m1_predictions = pd.read_csv(args.m1_predictions, dtype={"series_id": "string"})
    examples = filter_examples(build_examples(seasons), seasons, verbose=False)
    results = {
        "survivorship": evaluate_five_plus(examples, seasons, load_split(args.series_split),
                                          m1_predictions),
        "temporal": evaluate_temporal(examples, seasons, args.cutoff_year),
    }
    serialized = json.dumps(results, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
