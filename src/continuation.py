# Continuation classifier: after season N, does the show get another season?
# run from the project folder: python3 -m src.continuation
#
# label = 1 if IMDb has a season after N
# label = 0 if the show has ended (TVmaze) and N was its last season
# if the show is still running / TBD / not on TVmaze and N is its latest season,
# we don't know yet, so we skip it
#
# note: we check IMDb's full episode list for the last season instead of seasons.csv,
# because seasons.csv cuts some shows early (gaps or seasons with too few votes)

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.filters import long_season_series
from src.load_imdb import load_episodes
from src.paths import PROCESSED_DIR
from src.rating_features import rating_features


def make_examples(seasons, status, imdb_last):
    rows = []
    skipped = 0
    fixed = 0  # labels that would be wrong/skipped if we only used seasons.csv

    for show, group in seasons.sort_values("season").groupby("series_id"):
        group = group.reset_index(drop=True)
        last_in_table = group["season"].max()
        last_on_imdb = imdb_last.get(show, last_in_table)

        # start at season 2 so there are at least 2 ratings
        for i in range(1, len(group)):
            n = group.loc[i, "season"]

            if last_on_imdb > n:
                label = 1
                if n == last_in_table:
                    fixed += 1
            elif status.get(show) == "Ended":
                label = 0
            else:
                skipped += 1
                continue

            rows.append({
                "series_id": show,
                "season": n,
                "history_ratings": list(group.loc[:i, "mean_rating"]),
                "n_seasons": n,
                "n_episodes": group.loc[i, "n_episodes"],
                "log_votes": np.log(1 + group.loc[i, "total_votes"]),
                "label": label,
            })

    print("skipped (don't know yet):", skipped)
    print("labels fixed by checking IMDb:", fixed)
    return pd.DataFrame(rows)


def get_model(name, setting):
    if name == "logistic regression":
        # fill missing values, scale, then logistic regression
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=setting, class_weight="balanced", max_iter=2000))
    else:
        lr, leaves = setting
        return HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=300,
                                              class_weight="balanced", early_stopping=True,
                                              random_state=42)


def pick_setting(name, settings, X, y, groups):
    # 5-fold cross validation on the train set (grouped by show), keep the best AUC
    best_setting = None
    best_auc = 0
    for setting in settings:
        aucs = []
        for train_idx, test_idx in GroupKFold(n_splits=5).split(X, y, groups):
            model = get_model(name, setting)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            prob = model.predict_proba(X.iloc[test_idx])[:, 1]
            aucs.append(roc_auc_score(y.iloc[test_idx], prob))
        if np.mean(aucs) > best_auc:
            best_auc = np.mean(aucs)
            best_setting = setting
    return best_setting, best_auc


def main():
    seasons = pd.read_csv(PROCESSED_DIR / "seasons.csv", dtype={"series_id": "string"})
    content = pd.read_csv(PROCESSED_DIR / "content_features.csv", dtype={"series_id": "string"})
    split = pd.read_csv("splits/series_split.csv", dtype={"series_id": "string"})

    # leave out long-season shows (same rule as filters.py)
    long_shows = long_season_series(seasons)
    seasons = seasons[~seasons["series_id"].isin(long_shows)]
    print("long-season shows left out:", len(long_shows))

    status = content.groupby("series_id")["tvmaze_status"].first()

    # last season number on IMDb for each show (rated or not)
    print("loading IMDb episodes...")
    episodes = load_episodes(set(seasons["series_id"]))
    imdb_last = episodes.groupby("series_id")["season"].max()

    examples = make_examples(seasons, status, imdb_last)

    # add features
    examples = pd.concat([examples, rating_features(examples)], axis=1)
    genre_cols = [c for c in content.columns if c.startswith("genre_")]
    genres = content.drop_duplicates("series_id")[["series_id"] + genre_cols]
    examples = examples.merge(genres, on="series_id", how="left")
    examples = examples.merge(split, on="series_id", how="left")

    for s in ["train", "validation", "test"]:
        part = examples[examples["split"] == s]
        print(s, "examples:", len(part), "ended:", (part["label"] == 0).sum())

    rating_cols = ["last_rating", "mean_rating", "rating_trend", "rating_change",
                   "min_rating", "max_rating", "n_seasons", "n_episodes"]
    feature_sets = {
        "ratings": rating_cols,
        "ratings + genres": rating_cols + genre_cols,
        "ratings + genres + votes": rating_cols + genre_cols + ["log_votes"],
    }
    models = {
        "logistic regression": [0.01, 0.1, 1, 10],
        "gradient boosting": [(0.03, 15), (0.03, 31), (0.1, 15), (0.1, 31)],
    }

    train = examples[examples["split"] == "train"]
    results = {}
    predictions = examples[["series_id", "season", "label", "split"]].copy()

    for set_name, cols in feature_sets.items():
        for model_name, settings in models.items():
            setting, cv_auc = pick_setting(model_name, settings, train[cols], train["label"], train["series_id"])
            model = get_model(model_name, setting)
            model.fit(train[cols], train["label"])
            prob = model.predict_proba(examples[cols])[:, 1]

            name = set_name + " / " + model_name
            predictions[name] = prob
            results[name] = {"setting": setting, "cv_auc": round(cv_auc, 4)}

            for s in ["validation", "test"]:
                y = examples.loc[examples["split"] == s, "label"]
                p = prob[(examples["split"] == s).to_numpy()]
                guess = (p >= 0.5).astype(int)
                results[name][s] = {
                    "auc": round(roc_auc_score(y, p), 4),
                    "f1_ended": round(f1_score(y, guess, pos_label=0), 4),  # ended is the rare class
                    "f1_continued": round(f1_score(y, guess, pos_label=1), 4),
                }
            print(name, results[name])

    # ---- fixing the chances for the best model (this is what the demo shows) ----
    # class_weight="balanced" makes the model act like half the shows end, so all its
    # chances come out too low (e.g. it says 30% when ~70% of those shows continued).
    # The ranking is still fine (AUC), only the percentages are off.
    # Fix: isotonic regression, which learns "when the model says X, the real rate is Y".
    # To not cheat, we fit it on out-of-fold predictions from the TRAIN set only.
    best = "ratings + genres + votes / gradient boosting"
    cols = feature_sets["ratings + genres + votes"]
    setting = results[best]["setting"]
    oof = np.zeros(len(train))
    for train_idx, test_idx in GroupKFold(n_splits=5).split(train[cols], train["label"], train["series_id"]):
        model = get_model("gradient boosting", setting)
        model.fit(train[cols].iloc[train_idx], train["label"].iloc[train_idx])
        oof[test_idx] = model.predict_proba(train[cols].iloc[test_idx])[:, 1]
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    iso.fit(oof, train["label"])
    predictions["chance"] = iso.predict(predictions[best])

    # check: does the average chance now match how often shows really continued?
    results["calibration"] = {}
    for s in ["validation", "test"]:
        part = predictions[predictions["split"] == s]
        results["calibration"][s] = {
            "actual_continued_rate": round(part["label"].mean(), 4),
            "avg_chance_before": round(part[best].mean(), 4),
            "avg_chance_after": round(part["chance"].mean(), 4),
            "brier_before": round(brier_score_loss(part["label"], part[best]), 4),  # lower is better
            "brier_after": round(brier_score_loss(part["label"], part["chance"]), 4),
            "auc_after": round(roc_auc_score(part["label"], part["chance"]), 4),
        }
    print("calibration", results["calibration"])

    predictions = predictions[predictions["split"] != "train"]
    predictions.to_csv(PROCESSED_DIR / "continuation_predictions.csv", index=False)
    with open(PROCESSED_DIR / "continuation_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved to", PROCESSED_DIR)


if __name__ == "__main__":
    main()
