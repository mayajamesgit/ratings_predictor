import argparse
import sys
import time

import pandas as pd

from src.paths import PROCESSED_DIR, RAW_DIR

CHUNK_ROWS = 2_000_000
NA = "\\N"  # IMDb's missing-value marker
SERIES_TYPES = ["tvSeries", "tvMiniSeries"]  # same as src/season_table.py
CAST_CATEGORIES = {"actor", "actress"}


# helpers

def read_tsv_chunks(name: str, usecols: list[str]):
    """Yield chunks of an IMDb .tsv.gz file with only the needed columns, all as strings."""
    path = RAW_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.download_imdb` first.")
    return pd.read_csv(
        path,
        sep="\t",
        usecols=usecols,
        dtype=str,
        na_values=[NA],
        keep_default_na=False,  # titles like "NA" or "None" must stay text
        quoting=3,              # QUOTE_NONE: IMDb fields contain stray quote characters
        chunksize=CHUNK_ROWS,
    )


def filter_file(name: str, usecols: list[str], key: str, keep_ids: set[str]) -> pd.DataFrame:
    """Read a file in chunks and keep only rows whose `key` column is in `keep_ids`."""
    parts = [chunk[chunk[key].isin(keep_ids)] for chunk in read_tsv_chunks(name, usecols)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols)


def to_int(s: pd.Series) -> pd.Series:
    """Convert a string column to nullable integers (bad values become <NA>)."""
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def save_table(df: pd.DataFrame, name: str) -> None:
    """Save as parquet; fall back to gzipped CSV if no parquet engine is installed."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)
        print(f"  saved {name}.parquet  ({len(df):,} rows)")
    except ImportError:
        df.to_csv(PROCESSED_DIR / f"{name}.csv.gz", index=False)
        print(f"  saved {name}.csv.gz  ({len(df):,} rows)  [install pyarrow for parquet]")


def load_table(name: str) -> pd.DataFrame:
    """Load a processed table by name, whichever format it was saved in."""
    pq = PROCESSED_DIR / f"{name}.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    csv = PROCESSED_DIR / f"{name}.csv.gz"
    if csv.exists():
        # Only empty cells are missing. Otherwise a show titled "NA" would become NaN.
        return pd.read_csv(csv, keep_default_na=False, na_values=[""])
    raise FileNotFoundError(f"No processed table '{name}'. Run `python -m src.load_imdb` first.")


#per-file loaders

def load_series() -> pd.DataFrame:
    cols = ["tconst", "titleType", "primaryTitle", "startYear", "endYear",
            "runtimeMinutes", "genres"]
    parts = [c[c["titleType"].isin(SERIES_TYPES)]
             for c in read_tsv_chunks("title.basics.tsv.gz", cols)]
    df = pd.concat(parts, ignore_index=True).drop(columns="titleType")
    df = df.rename(columns={"tconst": "series_id", "primaryTitle": "title",
                            "startYear": "start_year", "endYear": "end_year",
                            "runtimeMinutes": "runtime_minutes"})
    for col in ["start_year", "end_year", "runtime_minutes"]:
        df[col] = to_int(df[col])
    return df


def load_episodes(series_ids: set[str]) -> pd.DataFrame:
    df = filter_file("title.episode.tsv.gz",
                     ["tconst", "parentTconst", "seasonNumber", "episodeNumber"],
                     key="parentTconst", keep_ids=series_ids)
    df = df.rename(columns={"tconst": "episode_id", "parentTconst": "series_id",
                            "seasonNumber": "season", "episodeNumber": "episode"})
    df["season"] = to_int(df["season"])
    df["episode"] = to_int(df["episode"])
    # Episodes with no season number can't be assigned to a season, so drop them.
    return df.dropna(subset=["season"]).reset_index(drop=True)


def load_ratings(episode_ids: set[str]) -> pd.DataFrame:
    df = filter_file("title.ratings.tsv.gz", ["tconst", "averageRating", "numVotes"],
                     key="tconst", keep_ids=episode_ids)
    df = df.rename(columns={"tconst": "episode_id", "averageRating": "avg_rating",
                            "numVotes": "num_votes"})
    df["avg_rating"] = pd.to_numeric(df["avg_rating"], errors="coerce")
    df["num_votes"] = to_int(df["num_votes"])
    return df


def load_crew(episode_ids: set[str]) -> pd.DataFrame:
    df = filter_file("title.crew.tsv.gz", ["tconst", "directors", "writers"],
                     key="tconst", keep_ids=episode_ids)
    return df.rename(columns={"tconst": "episode_id"})


def load_cast(episode_ids: set[str]) -> pd.DataFrame:
    parts = []
    for chunk in read_tsv_chunks("title.principals.tsv.gz",
                                 ["tconst", "ordering", "nconst", "category"]):
        keep = chunk["tconst"].isin(episode_ids) & chunk["category"].isin(CAST_CATEGORIES)
        parts.append(chunk[keep])
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={"tconst": "episode_id", "nconst": "person_id"})
    df["ordering"] = to_int(df["ordering"])
    return df


# pipeline

def build_all(min_seasons: int = 3) -> None:
    t0 = time.time()

    print("1/5 series (title.basics)")
    series = load_series()
    print(f"  {len(series):,} TV series and mini-series")

    print("2/5 episodes (title.episode)")
    episodes = load_episodes(set(series["series_id"]))
    n_seasons = episodes.groupby("series_id")["season"].nunique()
    keep_series = set(n_seasons[n_seasons >= min_seasons].index)
    episodes = episodes[episodes["series_id"].isin(keep_series)].reset_index(drop=True)
    series = series[series["series_id"].isin(keep_series)].reset_index(drop=True)
    print(f"  {len(series):,} series with >= {min_seasons} seasons, {len(episodes):,} episodes")
    save_table(series, "series")
    save_table(episodes, "episodes")

    episode_ids = set(episodes["episode_id"])

    print("3/5 ratings (title.ratings)")
    save_table(load_ratings(episode_ids), "ratings")

    print("4/5 crew (title.crew)")
    save_table(load_crew(episode_ids), "crew")

    print("5/5 cast (title.principals, the slowest step)")
    save_table(load_cast(episode_ids), "cast")

    print(f"Done in {time.time() - t0:.0f}s. Tables are in {PROCESSED_DIR}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter raw IMDb files to TV series tables.")
    parser.add_argument("--min-seasons", type=int, default=3,
                        help="keep series with at least this many seasons (default 3)")
    args = parser.parse_args()
    build_all(min_seasons=args.min_seasons)
    return 0


if __name__ == "__main__":
    sys.exit(main())
