"""Train the ratings-only models and export held-out predictions for the demo."""

import numpy as np
import pandas as pd

from src.examples import EXAMPLE_KEY, build_examples, regression_metrics
from src.filters import filter_examples
from src.m2 import make_gb, make_ridge, tune
from src.paths import ROOT
from src.rating_features import rating_features


def train_m1(seasons, split):
    examples = filter_examples(build_examples(seasons), seasons)
    examples = examples.merge(split, on="series_id", how="left", validate="many_to_one")
    if not examples["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Every eligible series needs a shared split assignment")
    features = rating_features(examples)
    train = examples["split"].eq("train")
    validation = examples["split"].eq("validation")
    test = examples["split"].eq("test")
    target_change = examples.loc[train, "target_rating"] - features.loc[train, "last_rating"]

    candidates = [
        ("ridge", make_ridge, [(alpha,) for alpha in (0.1, 1, 10, 100, 1000)]),
        ("gradient boosting", make_gb, [(rate, leaves) for rate in (0.03, 0.1)
                                        for leaves in (15, 31)]),
    ]
    models = {}
    validation_mae = {}
    for name, factory, grid in candidates:
        params, _ = tune(factory, grid, features.loc[train], target_change,
                         examples.loc[train, "series_id"])
        model = factory(*params).fit(features.loc[train], target_change)
        prediction = features.loc[validation, "last_rating"] + model.predict(features.loc[validation])
        validation_mae[name] = regression_metrics(examples.loc[validation, "target_rating"], prediction)["mae"]
        models[name] = model
        print(f"{name}: parameters {params}, validation MAE {validation_mae[name]:.6f}")

    winner = min(validation_mae, key=validation_mae.get)
    held_out = validation | test
    output = examples.loc[held_out, EXAMPLE_KEY + ["target_rating"]].copy()
    output["m1_prediction"] = features.loc[held_out, "last_rating"] + models[winner].predict(features.loc[held_out])
    if output.duplicated(EXAMPLE_KEY).any() or not np.isfinite(output["m1_prediction"]).all():
        raise ValueError("The demo export needs unique season keys and finite predictions")
    test_output = output.loc[examples.index[test]]
    metrics = regression_metrics(test_output["target_rating"], test_output["m1_prediction"])
    print(f"Selected {winner}: test MAE {metrics['mae']:.6f}, RMSE {metrics['rmse']:.6f}")
    return output


if __name__ == "__main__":
    seasons = pd.read_csv(ROOT / "shared/seasons.csv", dtype={"series_id": "string"})
    split = pd.read_csv(ROOT / "splits/series_split.csv", dtype={"series_id": "string"})
    predictions = train_m1(seasons, split)
    destination = ROOT / "shared/m1_predictions.csv"
    predictions.to_csv(destination, index=False)
    print(f"Saved {len(predictions)} predictions to {destination}")
