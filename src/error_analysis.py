# Error analysis: where do the models go wrong?
#
# run from the project folder: python3 -m src.error_analysis   (about 15 seconds)
#
# Uses the test split only. Compares three models on the same rows:
#   M0  last season's rating
#   M1  rating features only (gradient boosting, predicting the change, as in m2.py)
#   M2  rating features + all content groups (same model)
#
# Writes three tables to data/processed/:
#   error_by_genre.csv     MAE per genre (a series can count in several genres)
#   error_by_seasons.csv   MAE by how many seasons had aired before the target season
#   largest_misses.csv     the worst M2 predictions, to look at by hand
#
# "bias" = mean of (prediction - actual). Positive means the model predicts too high.

import pandas as pd

from src.ablation import build_data, make_gb
from src.load_imdb import load_table
from src.paths import PROCESSED_DIR

MIN_GENRE_EXAMPLES = 30   # skip genres with fewer test examples than this (too noisy)
N_MISSES = 25             # how many of the largest misses to list
# history_end_season ranges: (1,2] -> "2", (2,3] -> "3", (3,5] -> "4-5", and so on
SEASON_BINS = [1, 2, 3, 5, 9, 100]
SEASON_LABELS = ["2", "3", "4-5", "6-9", "10+"]


def test_predictions():
    # train M1 and M2 on the train split, predict the test split
    data, base_cols, groups, split = build_data()
    data = data.merge(split, on="series_id", how="left")
    train = data[data["split"] == "train"]
    test = data[data["split"] == "test"].copy()

    all_cols = base_cols + [c for cols in groups.values() for c in cols]
    for name, cols in [("m1", base_cols), ("m2", all_cols)]:
        model = make_gb()
        model.fit(train[cols], train["target_rating"])
        test[name] = model.predict(test[cols])
    test["m0"] = test["last_rating"]

    for m in ["m0", "m1", "m2"]:
        test[m + "_error"] = test[m] - test["target_rating"]
    return test, groups["genre"]


def summarize(rows, by):
    # MAE and bias of each model, per group
    out = rows.groupby(by, observed=True).agg(
        examples=("target_rating", "size"),
        series=("series_id", "nunique"),
        **{f"{m}_mae": (f"{m}_error", lambda e: e.abs().mean()) for m in ["m0", "m1", "m2"]},
        m2_bias=("m2_error", "mean"),
    )
    return out.round(4)


def by_genre(test, genre_cols):
    # one row per (example, genre) so a Comedy-Drama counts in both genres
    long = test.melt(id_vars=["series_id", "target_rating", "m0_error", "m1_error", "m2_error"],
                     value_vars=genre_cols, var_name="genre", value_name="has_genre")
    long = long[long["has_genre"] == 1]
    long["genre"] = long["genre"].str.replace("genre_", "", regex=False)
    table = summarize(long, "genre")
    table = table[table["examples"] >= MIN_GENRE_EXAMPLES]
    return table.sort_values("m2_mae", ascending=False)


def by_seasons(test):
    # history_end_season = how many seasons had aired before the one we predict
    test = test.copy()
    test["seasons_aired"] = pd.cut(test["history_end_season"], bins=SEASON_BINS,
                                   labels=SEASON_LABELS)
    return summarize(test, "seasons_aired")


def largest_misses(test):
    # the worst M2 predictions, with the context needed to explain them
    test = test.copy()
    try:
        titles = load_table("series")[["series_id", "title"]]
        test = test.merge(titles, on="series_id", how="left")
    except FileNotFoundError:
        test["title"] = ""   # series table only exists after running src.load_imdb
    test["abs_error"] = test["m2_error"].abs()
    test["history"] = test["history_ratings"].apply(lambda h: " ".join(f"{r:.1f}" for r in h))
    cols = ["series_id", "title", "target_season", "history", "target_rating", "m0", "m2",
            "m2_error", "n_episodes", "gap_years", "director_turnover", "writer_turnover"]
    worst = test.sort_values("abs_error", ascending=False).head(N_MISSES)[cols]
    return worst.round(2)


def main():
    test, genre_cols = test_predictions()
    print(f"test split: {len(test):,} examples from {test['series_id'].nunique():,} series\n")

    overall = summarize(test.assign(all="all"), "all")
    print("== overall ==\n", overall.to_string(), "\n")

    genre = by_genre(test, genre_cols)
    print(f"== by genre (at least {MIN_GENRE_EXAMPLES} test examples), hardest first ==")
    print(genre.to_string(), "\n")

    seasons = by_seasons(test)
    print("== by seasons already aired ==")
    print(seasons.to_string(), "\n")

    misses = largest_misses(test)
    print(f"== {N_MISSES} largest M2 misses ==")
    print(misses.to_string(index=False), "\n")

    # how much of the total error comes from the worst 5% of examples
    abs_err = test["m2_error"].abs().sort_values(ascending=False)
    top = abs_err.head(len(abs_err) // 20).sum() / abs_err.sum()
    print(f"the worst 5% of examples make up {top:.0%} of M2's total absolute error")

    genre.to_csv(PROCESSED_DIR / "error_by_genre.csv")
    seasons.to_csv(PROCESSED_DIR / "error_by_seasons.csv")
    misses.to_csv(PROCESSED_DIR / "largest_misses.csv", index=False)
    print("saved error_by_genre.csv, error_by_seasons.csv and largest_misses.csv to", PROCESSED_DIR)


if __name__ == "__main__":
    main()