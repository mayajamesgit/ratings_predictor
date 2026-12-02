# Ablation: which content feature groups help on top of M1's rating features?
#
# run from the project folder: python3 -m src.ablation   (about 1 minute)
#
# Base model = M1 (the six rating features from seasons 1..N).
# Then we add ONE feature group at a time, retrain, and compare to the base with the
# paired bootstrap (src/evaluation.py). The last version adds every group together.
#
# Feature groups (all describe season N+1 and are known before it airs):
#   genre          IMDb genres of the series
#   plot text      TVmaze summary -> TF-IDF -> SVD (fit on train series only)
#   crew turnover  share of new directors / writers, and how many there are
#   episode count  number of episodes in season N+1
#   gap            years since the previous season ended
#
# We use the same examples, filters, split and features as src/m2.py, and run it
# twice: with ridge and with gradient boosting, on the validation and the test split.
# Results are saved to data/processed/ablation_results.csv.

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import load_split, run_ablation
from src.examples import build_examples
from src.filters import filter_examples
from src.m2 import add_content_features, make_text_features
from src.paths import PROCESSED_DIR
from src.rating_features import rating_features

SEED = 42
RIDGE_ALPHA = 100   # m2.py's grouped CV picked 100 for M1 ridge


class PredictChange:
    # Like m2.py: learn the CHANGE from last season's rating, then add it back.
    # Next season is usually close to the last one, so the change is easier to learn.
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X, y - X["last_rating"])
        return self

    def predict(self, X):
        return X["last_rating"].to_numpy() + self.model.predict(X)


def make_ridge():
    # missing values -> median plus a "was missing" column, same as m2.py
    return PredictChange(make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                       StandardScaler(), Ridge(alpha=RIDGE_ALPHA)))


def make_gb():
    # gradient boosting handles missing values by itself; settings m2.py picked for M2
    return PredictChange(HistGradientBoostingRegressor(
        learning_rate=0.03, max_leaf_nodes=15, max_iter=300,
        early_stopping=True, random_state=SEED))


def build_data():
    # same steps as m2.py: examples -> filters -> rating features -> content -> plot text
    seasons = pd.read_csv(PROCESSED_DIR / "seasons.csv", dtype={"series_id": "string"})
    content = pd.read_csv(PROCESSED_DIR / "content_features.csv", dtype={"series_id": "string"},
                          low_memory=False)
    split = load_split()

    examples = build_examples(seasons)
    examples = filter_examples(examples, seasons, verbose=False)
    ratings = rating_features(examples).drop(columns="last_rating")
    examples, genre_cols = add_content_features(examples, seasons, content)
    examples = pd.concat([examples, ratings], axis=1)
    examples["summary"] = examples["summary"].fillna("")

    # plot text: fit TF-IDF + SVD on training series only, so nothing leaks from test
    is_train = examples["series_id"].isin(split.loc[split["split"] == "train", "series_id"])
    text, text_cols = make_text_features(examples.loc[is_train, "summary"], examples["summary"])
    examples = pd.concat([examples, text], axis=1)

    base_cols = ["last_rating"] + list(ratings.columns)
    groups = {
        "genre": genre_cols,
        "plot text": text_cols,
        "crew turnover": ["director_turnover", "writer_turnover", "n_directors", "n_writers"],
        "episode count": ["n_episodes"],
        "gap": ["gap_years"],
    }
    return examples, base_cols, groups, split


def main():
    data, base_cols, groups, split = build_data()
    print(f"{len(data):,} examples, base = {len(base_cols)} rating features, "
          f"{len(groups)} content groups\n")

    tables = []
    for model_name, make_model in [("ridge", make_ridge), ("gradient boosting", make_gb)]:
        for eval_split in ["validation", "test"]:
            table = run_ablation(data, base_cols, groups, split, eval_split=eval_split,
                                 make_model=make_model)
            table.insert(0, "split", eval_split)
            table.insert(0, "model", model_name)
            tables.append(table)

            print(f"== {model_name}, {eval_split} ==")
            show = table[["version", "n_features", "mae", "diff_vs_base", "ci_low", "ci_high"]]
            print(show.round(4).to_string(index=False), "\n")

    results = pd.concat(tables, ignore_index=True)
    out = PROCESSED_DIR / "ablation_results.csv"
    results.to_csv(out, index=False)
    print("saved", out)
    print("diff_vs_base < 0 means the group lowers MAE; it only counts if ci_high < 0 too.")


if __name__ == "__main__":
    main()