# Tools for comparing models fairly.
#
# 1. Paired bootstrap: is model B really better than model A, or is it luck?
#
#    python3 -m src.evaluation compare data/processed/m0_predictions.csv m0_prediction \
#                                      data/processed/m2_predictions.csv m2_prediction
#
#    Both files need series_id, target_season and target_rating, plus the prediction
#    column named on the command line. Rows are matched on (series_id, target_season),
#    and only rows in the chosen split (default: test) of splits/series_split.csv are used.
#
#    We resample whole series, not single examples, because examples from the same
#    show are not independent. Each round draws series with replacement, recomputes
#    both models' MAE on those series, and records the difference.
#
# 2. Ablation: which feature groups help?
#
#    from src.evaluation import run_ablation
#    table = run_ablation(data, base_cols, groups, split)
#
#    Starts from the base features (e.g. the M1 rating features), adds one feature
#    group at a time, and reports each version's error and its bootstrap difference
#    from the base model. Use the validation split while choosing features, and
#    report the final numbers on the test split.

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.paths import ROOT

KEY = ["series_id", "target_season"]
TARGET = "target_rating"
SHARED_SPLIT = ROOT / "splits" / "series_split.csv"
DEFAULT_ROUNDS = 2000   # number of bootstrap rounds
DEFAULT_SEED = 42


# ---------------------------------------------------------------- paired bootstrap

def paired_bootstrap(df, pred_a, pred_b, target=TARGET, rounds=DEFAULT_ROUNDS, seed=DEFAULT_SEED):
    # Bootstrap the difference in MAE between two models, resampling whole series.
    # diff = MAE(B) - MAE(A), so a negative diff means B is better.
    # Returns both MAEs, diff, a 95% confidence interval for diff, and a p-value.
    cols = ["series_id", target, pred_a, pred_b]
    missing = set(cols).difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    data = df[cols].dropna()
    if data.empty:
        raise ValueError("No rows with a target and both predictions")

    err_a = (data[target] - data[pred_a]).abs()
    err_b = (data[target] - data[pred_b]).abs()

    # add up the errors per series, so each bootstrap round is just a few multiplications
    per_series = pd.DataFrame({"a": err_a, "b": err_b, "n": 1,
                               "series_id": data["series_id"]}).groupby("series_id").sum()
    sum_a = per_series["a"].to_numpy(float)
    sum_b = per_series["b"].to_numpy(float)
    n = per_series["n"].to_numpy(float)
    n_series = len(per_series)

    # counts[r, s] = how many times series s was drawn in round r
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_series, np.full(n_series, 1 / n_series), size=rounds)
    total = counts @ n
    diffs = (counts @ sum_b - counts @ sum_a) / total

    # two-sided p-value: how often the bootstrap difference lands on the other side of 0
    p_value = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())

    return {
        "model_a": pred_a,
        "model_b": pred_b,
        "series": n_series,
        "examples": len(data),
        "mae_a": float(err_a.mean()),
        "mae_b": float(err_b.mean()),
        "diff": float(err_b.mean() - err_a.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_value": float(min(p_value, 1.0)),
        "rounds": rounds,
        "seed": seed,
    }


# ---------------------------------------------------------------- ablation

def default_model():
    # ridge regression; the imputer fills missing values (content features have gaps)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))


def fit_predict(data, cols, split, eval_split, make_model=default_model):
    # train on the train split using `cols`, then predict the `eval_split` rows
    # returns the predictions and the rows they belong to
    rows = data.merge(split, on="series_id", how="inner", validate="many_to_one")
    train = rows[rows["split"] == "train"]
    test = rows[rows["split"] == eval_split]
    if train.empty or test.empty:
        raise ValueError(f"Need rows in both 'train' and '{eval_split}'")
    model = make_model()
    model.fit(train[cols], train[TARGET])
    return pd.Series(model.predict(test[cols]), index=test.index), test


def run_ablation(data, base_cols, groups, split, eval_split="validation",
                 make_model=default_model, rounds=DEFAULT_ROUNDS, seed=DEFAULT_SEED):
    # Add each feature group to the base features on its own, and compare to the base.
    # One row per version: its MAE and RMSE on `eval_split`, and the bootstrap
    # difference in MAE from the base model (negative means the group helps).
    # The last row ("all groups") uses the base plus every group together.

    # check every column exists before training anything
    for name, cols in {"base": base_cols, **groups}.items():
        absent = set(cols).difference(data.columns)
        if absent:
            raise ValueError(f"Group '{name}' has columns not in the data: {sorted(absent)}")

    base_pred, rows = fit_predict(data, base_cols, split, eval_split, make_model)

    versions = {"base": base_cols}
    for group_name, group_cols in groups.items():
        versions["+ " + group_name] = base_cols + group_cols
    versions["all groups"] = base_cols + [c for cols in groups.values() for c in cols]

    results = []
    for name, cols in versions.items():
        pred, _ = fit_predict(data, cols, split, eval_split, make_model)
        frame = rows[["series_id", TARGET]].assign(base=base_pred, version=pred)
        err = frame[TARGET] - frame["version"]
        boot = paired_bootstrap(frame, "base", "version", rounds=rounds, seed=seed)
        results.append({
            "version": name,
            "n_features": len(cols),
            "mae": float(err.abs().mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "diff_vs_base": boot["diff"],
            "ci_low": boot["ci_low"],
            "ci_high": boot["ci_high"],
            "p_value": boot["p_value"],
        })
    return pd.DataFrame(results)


# ---------------------------------------------------------------- command line

def load_split(path=SHARED_SPLIT):
    split = pd.read_csv(path, dtype={"series_id": "string"})
    split["series_id"] = split["series_id"].str.strip()
    return split


def compare_files(file_a, col_a, file_b, col_b, split_path=SHARED_SPLIT, eval_split="test",
                  rounds=DEFAULT_ROUNDS, seed=DEFAULT_SEED):
    # merge two prediction files on (series_id, target_season), keep one split, and bootstrap
    if col_a == col_b:
        raise ValueError("The two prediction columns need different names")
    a = pd.read_csv(file_a, dtype={"series_id": "string"})[KEY + [TARGET, col_a]]
    b = pd.read_csv(file_b, dtype={"series_id": "string"})[KEY + [col_b]]
    merged = a.merge(b, on=KEY, how="inner", validate="one_to_one")
    if len(merged) != len(a) or len(merged) != len(b):
        print(f"note: {len(merged):,} rows match ({len(a):,} in A, {len(b):,} in B)",
              file=sys.stderr)

    split = load_split(split_path)
    merged = merged.merge(split, on="series_id", how="inner")
    merged = merged[merged["split"] == eval_split]
    result = paired_bootstrap(merged, col_a, col_b, rounds=rounds, seed=seed)
    result["split"] = eval_split
    return result


def main():
    parser = argparse.ArgumentParser(description="Paired bootstrap comparison of two models.")
    sub = parser.add_subparsers(dest="command", required=True)
    cmp_ = sub.add_parser("compare", help="compare two prediction files")
    cmp_.add_argument("file_a", type=Path)
    cmp_.add_argument("col_a")
    cmp_.add_argument("file_b", type=Path)
    cmp_.add_argument("col_b")
    cmp_.add_argument("--split", default="test", choices=["train", "validation", "test"])
    cmp_.add_argument("--series-split", type=Path, default=SHARED_SPLIT)
    cmp_.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    args = parser.parse_args()

    result = compare_files(args.file_a, args.col_a, args.file_b, args.col_b,
                           args.series_split, args.split, args.rounds)
    print(json.dumps(result, indent=2))

    # plain-language verdict
    if result["ci_high"] < 0:
        print("Model B has lower MAE, and the 95% interval excludes 0.")
    elif result["ci_low"] > 0:
        print("Model A has lower MAE, and the 95% interval excludes 0.")
    else:
        print("The 95% interval includes 0, so the difference may be chance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())