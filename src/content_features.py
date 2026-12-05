# Build pre-airing content features for every season in seasons.csv.

import sys

import pandas as pd

from src.load_imdb import load_table
from src.paths import PROCESSED_DIR


def people_per_season(crew: pd.DataFrame, episodes: pd.DataFrame, column: str) -> pd.Series:
    """Map (series_id, season) -> set of person ids in `column` ("directors" or "writers")."""
    df = episodes[["episode_id", "series_id", "season"]].merge(
        crew[["episode_id", column]], on="episode_id")
    df = df.dropna(subset=[column])
    df[column] = df[column].str.split(",")          # "nm1,nm2" -> ["nm1", "nm2"]
    df = df.explode(column)
    return df.groupby(["series_id", "season"])[column].agg(set)


def turnover(current: set, previous: set) -> float:
    """Share of this season's people who were not in the previous season."""
    if not current or not previous:
        return float("nan")   # unknown, rather than pretending it is 0 or 1
    return len(current - previous) / len(current)


def add_turnover(feats: pd.DataFrame, people: pd.Series, name: str) -> pd.DataFrame:
    sets = people.to_dict()
    values, counts = [], []
    for sid, s in zip(feats["series_id"], feats["season"]):
        cur = sets.get((sid, s), set())
        prev = sets.get((sid, s - 1), set())
        values.append(turnover(cur, prev) if s > 1 else float("nan"))
        counts.append(len(cur) if cur else float("nan"))
    feats[f"{name}_turnover"] = values
    feats[f"n_{name}s"] = counts
    return feats


def add_gap(feats: pd.DataFrame, seasons: pd.DataFrame) -> pd.DataFrame:
    """Gap before each season in years: TVmaze dates first, IMDb years as a fallback."""
    # IMDb: start year of season s minus end year of season s-1 (whole years only)
    imdb = seasons[["series_id", "season", "start_year", "end_year"]].copy()
    prev = imdb[["series_id", "season", "end_year"]].copy()
    prev["season"] += 1
    imdb = imdb.merge(prev.rename(columns={"end_year": "prev_end_year"}),
                      on=["series_id", "season"], how="left")
    imdb["gap_imdb"] = imdb["start_year"] - imdb["prev_end_year"]
    imdb.loc[imdb["gap_imdb"] < 0, "gap_imdb"] = float("nan")   # bad year data, e.g. IMDb season numbering

    feats = feats.merge(imdb[["series_id", "season", "gap_imdb"]],
                        on=["series_id", "season"], how="left")

    # TVmaze: premiere date of season s minus end date of season s-1 (in days, then years)
    try:
        tv = load_table("tvmaze_seasons")
    except FileNotFoundError:
        print("  no tvmaze_seasons table, using IMDb years only")
        tv = None
    if tv is not None and len(tv):
        tv = tv.copy()
        tv["season"] = pd.to_numeric(tv["season"], errors="coerce")
        tv["premiere_date"] = pd.to_datetime(tv["premiere_date"], errors="coerce")
        tv["end_date"] = pd.to_datetime(tv["end_date"], errors="coerce")
        tv_prev = tv[["series_id", "season", "end_date"]].copy()
        tv_prev["season"] += 1
        tv = tv.merge(tv_prev.rename(columns={"end_date": "prev_end_date"}),
                      on=["series_id", "season"], how="left")
        tv["gap_tvmaze"] = (tv["premiere_date"] - tv["prev_end_date"]).dt.days / 365.25
        # negative gaps mean overlapping or bad dates, so don't trust them
        tv.loc[tv["gap_tvmaze"] < 0, "gap_tvmaze"] = float("nan")
        feats = feats.merge(tv[["series_id", "season", "gap_tvmaze"]],
                            on=["series_id", "season"], how="left")
    else:
        feats["gap_tvmaze"] = float("nan")

    feats["gap_years"] = feats["gap_tvmaze"].fillna(feats["gap_imdb"])
    feats["gap_source"] = None
    feats.loc[feats["gap_imdb"].notna(), "gap_source"] = "imdb"
    feats.loc[feats["gap_tvmaze"].notna(), "gap_source"] = "tvmaze"
    return feats.drop(columns=["gap_imdb", "gap_tvmaze"])


def add_series_features(feats: pd.DataFrame) -> pd.DataFrame:
    series = load_table("series")[["series_id", "genres"]]
    genres = series.set_index("series_id")["genres"].fillna("").str.get_dummies(sep=",")
    genres = genres.add_prefix("genre_").reset_index()
    feats = feats.merge(genres, on="series_id", how="left")
    genre_cols = [c for c in feats.columns if c.startswith("genre_")]
    feats[genre_cols] = feats[genre_cols].fillna(0).astype(int)

    try:
        tv = load_table("tvmaze_series")[["series_id", "summary", "status"]]
        tv = tv.rename(columns={"status": "tvmaze_status"})
    except FileNotFoundError:
        print("  no tvmaze_series table, summary and status left empty")
        tv = pd.DataFrame(columns=["series_id", "summary", "tvmaze_status"])
    return feats.merge(tv, on="series_id", how="left")


def build_content_features() -> pd.DataFrame:
    seasons = pd.read_csv(PROCESSED_DIR / "seasons.csv")
    feats = seasons[["series_id", "season"]].copy()
    print(f"{feats['series_id'].nunique():,} series, {len(feats):,} seasons")

    print("crew turnover")
    crew = load_table("crew")
    episodes = load_table("episodes")
    episodes["season"] = pd.to_numeric(episodes["season"], errors="coerce")
    for col, name in [("directors", "director"), ("writers", "writer")]:
        feats = add_turnover(feats, people_per_season(crew, episodes, col), name)

    print("gap since previous season")
    feats = add_gap(feats, seasons)

    print("genres, summary, status")
    feats = add_series_features(feats)

    # report how complete each feature is, for the report's data section
    print("\nShare of seasons (after season 1) with a value:")
    later = feats[feats["season"] > 1]
    for col in ["director_turnover", "writer_turnover", "gap_years"]:
        print(f"  {col:18s} {later[col].notna().mean():6.1%}")
    print(f"  {'summary':18s} {feats.drop_duplicates('series_id')['summary'].notna().mean():6.1%}"
          " of series")
    print("  gap source:", later["gap_source"].value_counts().to_dict())
    return feats


def main() -> int:
    feats = build_content_features()
    out = PROCESSED_DIR / "content_features.csv"
    feats.to_csv(out, index=False)
    print(f"\nsaved {out} ({len(feats):,} rows, {feats.shape[1]} columns)")
    return 0


if __name__ == "__main__":
    sys.exit(main())