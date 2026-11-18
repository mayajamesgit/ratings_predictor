"""Build the season-level table: one row per (series, season).

Input DataFrames follow the IMDb TSV schemas (already parsed, "\\N" -> NaN):
  episodes: tconst, parentTconst, seasonNumber, episodeNumber      (title.episode)
  ratings:  tconst, averageRating, numVotes                         (title.ratings)
  basics:   tconst, titleType, startYear  (optional)                (title.basics)

The functions take DataFrames rather than file paths, so they work with
Person 1's loaders or with the small `load_tsv` helper at the bottom.

Cleaning rules (all are parameters; defaults are what we report):
  * Episodes with no season number are dropped (can't place them in a season).
  * Season 0 is dropped (IMDb uses it for specials / pilots / extras).
  * Series whose season numbers look like years (>= 1900, e.g. talk shows
    numbered "season 2005") are dropped: their "seasons" aren't seasons.
  * Episodes with fewer than MIN_VOTES votes are dropped before averaging.
  * A season needs at least MIN_RATED_EPISODES rated episodes to get a rating.
  * Each series is cut at its first missing season: if seasons 1, 2, 4 survive,
    only 1-2 are kept, because the model needs an unbroken 1..N sequence.
  * Series with fewer than MIN_SEASONS seasons left are dropped.
"""

from __future__ import annotations

import pandas as pd

MIN_VOTES = 20
MIN_RATED_EPISODES = 2
MIN_SEASONS = 3
YEAR_LIKE_SEASON = 1900
SERIES_TYPES = ("tvSeries", "tvMiniSeries")


def build_season_table(
    episodes: pd.DataFrame,
    ratings: pd.DataFrame,
    basics: pd.DataFrame | None = None,
    min_votes: int = MIN_VOTES,
    min_rated_episodes: int = MIN_RATED_EPISODES,
    min_seasons: int = MIN_SEASONS,
    report: dict | None = None,
) -> pd.DataFrame:
    """Return one row per kept (series, season), sorted by series then season.

    Columns:
      series_id, season, mean_rating (target), weighted_rating (vote-weighted),
      median_rating, n_episodes (all listed episodes, rated or not),
      n_rated_episodes, total_votes, and start_year / end_year if basics given.

    If `report` is a dict, counts of what each step removed are written into
    it, for the report's data section.
    """
    rep = report if report is not None else {}
    ep = episodes[["tconst", "parentTconst", "seasonNumber", "episodeNumber"]].copy()
    ep["seasonNumber"] = pd.to_numeric(ep["seasonNumber"], errors="coerce")
    rep["episodes_in"] = len(ep)

    # Keep only real TV series as parents (drops e.g. episodes of video games).
    if basics is not None and "titleType" in basics:
        series_ids = basics.loc[basics["titleType"].isin(SERIES_TYPES), "tconst"]
        before = len(ep)
        ep = ep[ep["parentTconst"].isin(series_ids)]
        rep["dropped_non_series_parent"] = before - len(ep)

    missing = ep["seasonNumber"].isna()
    rep["dropped_missing_season"] = int(missing.sum())
    ep = ep[~missing]

    zero = ep["seasonNumber"] == 0
    rep["dropped_season_0"] = int(zero.sum())
    ep = ep[~zero]

    year_like = ep.groupby("parentTconst")["seasonNumber"].transform("max") >= YEAR_LIKE_SEASON
    rep["dropped_year_numbered_series"] = int(ep.loc[year_like, "parentTconst"].nunique())
    ep = ep[~year_like]
    ep["seasonNumber"] = ep["seasonNumber"].astype(int)

    # Episode count per season counts every listed episode, rated or not:
    # it's a pre-airing feature, so it shouldn't depend on later votes.
    keys = ["parentTconst", "seasonNumber"]
    n_episodes = ep.groupby(keys).size().rename("n_episodes")

    rated = ep.merge(ratings[["tconst", "averageRating", "numVotes"]], on="tconst", how="inner")
    rep["episodes_with_rating"] = len(rated)
    low = rated["numVotes"] < min_votes
    rep["dropped_low_votes"] = int(low.sum())
    rated = rated[~low]

    rated["_wsum"] = rated["averageRating"] * rated["numVotes"]
    g = rated.groupby(keys)
    seasons = pd.DataFrame({
        "mean_rating": g["averageRating"].mean(),
        "median_rating": g["averageRating"].median(),
        "_wsum": g["_wsum"].sum(),
        "total_votes": g["numVotes"].sum(),
        "n_rated_episodes": g.size(),
    })
    seasons["weighted_rating"] = seasons.pop("_wsum") / seasons["total_votes"]
    seasons = seasons.join(n_episodes).reset_index()

    thin = seasons["n_rated_episodes"] < min_rated_episodes
    rep["dropped_thin_seasons"] = int(thin.sum())
    seasons = seasons[~thin]

    # Cut each series at its first gap so seasons run 1, 2, ..., k.
    seasons = seasons.sort_values(keys)
    expected = seasons.groupby("parentTconst").cumcount() + 1
    seasons = seasons[seasons["seasonNumber"] == expected]
    # Seasons are increasing, so once one is skipped every later season number
    # stays above its position: only the unbroken prefix passes. A series that
    # doesn't start at season 1 keeps nothing.
    rep["dropped_after_gap"] = int((~thin).sum()) - len(seasons)

    n_seasons = seasons.groupby("parentTconst")["seasonNumber"].transform("size")
    short = n_seasons < min_seasons
    rep["dropped_short_series"] = int(seasons.loc[short, "parentTconst"].nunique())
    seasons = seasons[~short]

    if basics is not None and "startYear" in basics:
        years = ep[["tconst", *keys]].merge(basics[["tconst", "startYear"]], on="tconst")
        years["startYear"] = pd.to_numeric(years["startYear"], errors="coerce")
        span = years.groupby(keys)["startYear"].agg(start_year="min", end_year="max")
        seasons = seasons.merge(span.reset_index(), on=keys, how="left")

    seasons = seasons.rename(columns={"parentTconst": "series_id", "seasonNumber": "season"})
    cols = ["series_id", "season", "mean_rating", "weighted_rating", "median_rating",
            "n_episodes", "n_rated_episodes", "total_votes"]
    cols += [c for c in ("start_year", "end_year") if c in seasons]
    out = seasons[cols].reset_index(drop=True)
    out["n_episodes"] = out["n_episodes"].astype(int)
    rep["series_out"] = int(out["series_id"].nunique())
    rep["seasons_out"] = len(out)
    return out


def load_tsv(path: str, usecols: list[str] | None = None) -> pd.DataFrame:
    """Minimal IMDb TSV reader; swap for Person 1's loaders when ready."""
    return pd.read_csv(path, sep="\t", na_values="\\N", usecols=usecols,
                       quoting=3, dtype=str, low_memory=False)


def load_and_build(data_dir: str = "data/raw", **kwargs) -> pd.DataFrame:
    """Read the three IMDb files from `data_dir` and build the table."""
    episodes = load_tsv(f"{data_dir}/title.episode.tsv.gz")
    ratings = load_tsv(f"{data_dir}/title.ratings.tsv.gz")
    ratings["averageRating"] = ratings["averageRating"].astype(float)
    ratings["numVotes"] = ratings["numVotes"].astype(int)
    basics = load_tsv(f"{data_dir}/title.basics.tsv.gz",
                      usecols=["tconst", "titleType", "startYear"])
    return build_season_table(episodes, ratings, basics, **kwargs)
