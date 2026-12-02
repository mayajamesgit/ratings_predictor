# M2: past ratings + content features -> next season's rating
#
# run from the project folder: python3 -m src.m2
#
# steps:
#   1. build examples (seasons 1..N -> season N+1) and apply filter_examples
#   2. rating features from seasons 1..N (Kuro's rating_features, same as M1)
#   3. content features for season N+1 (known before it airs)
#   4. plot summary -> TF-IDF -> SVD (fit on train series only)
#   5. train ridge and gradient boosting, tune with grouped CV on train
#   6. report MAE/RMSE with and without plot text, save m2_predictions.csv

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.examples import build_examples, regression_metrics
from src.filters import filter_examples
from src.paths import PROCESSED_DIR
from src.rating_features import rating_features  # Kuro's shared M1 features

SVD_COMPONENTS = 20
SEED = 42

# content features for the target season (from content_features.csv + n_episodes)
CONTENT_COLS = ["n_episodes", "gap_years", "director_turnover", "writer_turnover",
                "n_directors", "n_writers"]


def add_content_features(examples, seasons, content):
    # use season N+1's row, since that's what is known before it airs
    target = content.merge(seasons[["series_id", "season", "n_episodes"]], on=["series_id", "season"])
    target = target.rename(columns={"season": "target_season"})
    genre_cols = [c for c in content.columns if c.startswith("genre_")]
    keep = ["series_id", "target_season", "summary"] + CONTENT_COLS + genre_cols
    out = examples.merge(target[keep], on=["series_id", "target_season"], how="left")
    return out, genre_cols


def make_text_features(train_text, all_text):
    # TF-IDF + SVD, fit on training series only so nothing leaks from the test set
    # (each series has one summary, so fit on unique summaries not one per example)
    tfidf = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.5, sublinear_tf=True)
    svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=SEED)
    train_unique = train_text.drop_duplicates()
    svd.fit(tfidf.fit_transform(train_unique))
    text = svd.transform(tfidf.transform(all_text))
    cols = ["plot_" + str(i) for i in range(SVD_COMPONENTS)]
    return pd.DataFrame(text, columns=cols, index=all_text.index), cols


def make_ridge(alpha):
    # missing values (e.g. turnover for seasons with no credits) -> median + a "was missing" column
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(), Ridge(alpha=alpha))


def make_gb(lr, leaves):
    # gradient boosting handles missing values by itself
    return HistGradientBoostingRegressor(learning_rate=lr, max_leaf_nodes=leaves, max_iter=300,
                                         early_stopping=True, random_state=SEED)


def tune(make_model, param_list, X, y, groups):
    # grouped CV so the same series is never in both the fold's train and test
    best_params, best_mae = None, None
    for params in param_list:
        maes = []
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            model = make_model(*params)
            model.fit(X.iloc[tr], y.iloc[tr])
            maes.append(np.abs(model.predict(X.iloc[te]) - y.iloc[te]).mean())
        mae = np.mean(maes)
        if best_mae is None or mae < best_mae:
            best_params, best_mae = params, mae
    return best_params, best_mae


def main():
    seasons = pd.read_csv(PROCESSED_DIR / "seasons.csv", dtype={"series_id": "string"})
    content = pd.read_csv(PROCESSED_DIR / "content_features.csv", dtype={"series_id": "string"})
    split = pd.read_csv("splits/series_split.csv", dtype={"series_id": "string"})

    examples = build_examples(seasons)
    examples = filter_examples(examples, seasons)
    examples = examples.merge(split, on="series_id", how="left")

    # last_rating is already a column from build_examples, so drop the duplicate
    ratings = rating_features(examples).drop(columns="last_rating")
    examples, genre_cols = add_content_features(examples, seasons, content)
    examples = pd.concat([examples, ratings], axis=1)
    examples["summary"] = examples["summary"].fillna("")

    is_train = examples["split"] == "train"
    text, text_cols = make_text_features(examples.loc[is_train, "summary"], examples["summary"])
    examples = pd.concat([examples, text], axis=1)

    rating_cols = ["last_rating"] + list(ratings.columns)
    feature_sets = {
        "M1 (ratings only)": rating_cols,
        "M2 without plot text": rating_cols + CONTENT_COLS + genre_cols,
        "M2 with plot text": rating_cols + CONTENT_COLS + genre_cols + text_cols,
    }

    # we predict the CHANGE from last season and add it back,
    # since next season is usually close to the last one
    examples["target_change"] = examples["target_rating"] - examples["last_rating"]
    train = examples[is_train]

    ridge_params = [(a,) for a in [0.1, 1, 10, 100, 1000]]
    gb_params = [(lr, leaves) for lr in [0.03, 0.1] for leaves in [15, 31]]

    results = {}
    predictions = examples[["series_id", "target_season", "target_rating", "split", "last_rating"]].copy()
    predictions = predictions.rename(columns={"last_rating": "m0_prediction"})

    for set_name, cols in feature_sets.items():
        for model_name, make_model, params in [("ridge", make_ridge, ridge_params),
                                               ("gradient boosting", make_gb, gb_params)]:
            best, cv_mae = tune(make_model, params, train[cols], train["target_change"], train["series_id"])
            model = make_model(*best)
            model.fit(train[cols], train["target_change"])
            pred = examples["last_rating"] + model.predict(examples[cols])

            name = set_name + " / " + model_name
            predictions[name] = pred
            results[name] = {"params": list(best), "cv_mae": round(cv_mae, 4)}
            for s in ["validation", "test"]:
                rows = examples["split"] == s
                m = regression_metrics(examples.loc[rows, "target_rating"], pred[rows])
                results[name][s] = {k: round(v, 4) for k, v in m.items()}
            print(name, results[name])

    # M0 for comparison
    for s in ["validation", "test"]:
        rows = examples["split"] == s
        m = regression_metrics(examples.loc[rows, "target_rating"], examples.loc[rows, "last_rating"])
        results.setdefault("M0", {})[s] = {k: round(v, 4) for k, v in m.items()}
    print("M0", results["M0"])

    # pick the M2 model (ridge or gradient boosting) with the lower validation MAE
    def pick(set_name):
        options = [set_name + " / ridge", set_name + " / gradient boosting"]
        return min(options, key=lambda n: results[n]["validation"]["mae"])

    best_text = pick("M2 with plot text")
    best_no_text = pick("M2 without plot text")
    print("chosen M2:", best_text, "| chosen M2 without text:", best_no_text)

    out = predictions[["series_id", "target_season", "target_rating", "split"]].copy()
    out["m2_prediction"] = predictions[best_text]
    out["m2_no_text_prediction"] = predictions[best_no_text]
    out = out[out["split"].isin(["validation", "test"])]
    out.to_csv(PROCESSED_DIR / "m2_predictions.csv", index=False)

    results["chosen"] = {"m2_prediction": best_text, "m2_no_text_prediction": best_no_text}
    with open(PROCESSED_DIR / "m2_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved m2_predictions.csv and m2_metrics.json to", PROCESSED_DIR)


if __name__ == "__main__":
    main()
