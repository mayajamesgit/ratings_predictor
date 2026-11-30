# Filters for the forecasting examples (run right after build_examples).
#
# We don't change the season table itself, because the shared split was made from it.
# Instead we drop some examples after they're built:
#   1. series with any season over 50 episodes (daily shows, soaps, etc)
#   2. examples whose target season started in 2026 (might still be airing,
#      so the rating could be incomplete)
#
# Usage:
#   from src.examples import build_examples
#   from src.filters import filter_examples
#   examples = build_examples(seasons)
#   examples = filter_examples(examples, seasons)

import pandas as pd

MAX_EPISODES = 50   # a season with more episodes than this counts as a "long season"
STILL_AIRING_YEAR = 2026


def long_season_series(seasons):
    # list of series ids that have at least one season over MAX_EPISODES episodes
    long_seasons = seasons[seasons["n_episodes"] > MAX_EPISODES]
    return set(long_seasons["series_id"].astype(str))


def filter_examples(examples, seasons, verbose=True):
    start = len(examples)

    # rule 1: drop long-season series
    long_series = long_season_series(seasons)
    is_long = examples["series_id"].astype(str).isin(long_series)
    n_long_examples = is_long.sum()
    n_long_series = examples.loc[is_long, "series_id"].nunique()
    examples = examples[~is_long]

    # rule 2: drop examples where the target season started in 2026
    # (if the start year is missing we keep it since we can't tell)
    if "target_start_year" in examples.columns:
        target_year = pd.to_numeric(examples["target_start_year"], errors="coerce")
        is_recent = target_year >= STILL_AIRING_YEAR
    else:
        print("warning: no target_start_year column, skipping the 2026 rule")
        is_recent = pd.Series(False, index=examples.index)
    n_recent = is_recent.sum()
    examples = examples[~is_recent]

    if verbose:
        print("examples before filtering:", start)
        print("long-season series dropped:", n_long_series, "series,", n_long_examples, "examples")
        print("target season started in", STILL_AIRING_YEAR, "dropped:", n_recent, "examples")
        print("examples left:", len(examples), "from", examples["series_id"].nunique(), "series")

    return examples.reset_index(drop=True)


if __name__ == "__main__":
    # quick check: python3 -m src.filters
    from src.examples import build_examples
    from src.paths import PROCESSED_DIR

    seasons = pd.read_csv(PROCESSED_DIR / "seasons.csv", dtype={"series_id": "string"})
    examples = build_examples(seasons)
    filtered = filter_examples(examples, seasons)

    # how many are left in each split
    split = pd.read_csv("splits/series_split.csv", dtype={"series_id": "string"})
    filtered = filtered.merge(split, on="series_id", how="left")
    print(filtered["split"].value_counts())
