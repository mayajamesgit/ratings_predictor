#Fetch plot summaries, status and season dates from TVmaze, with a local cache.

import argparse
import html
import json
import re
import sys
import time

import pandas as pd
import requests

from src.load_imdb import save_table
from src.paths import PROCESSED_DIR, TVMAZE_CACHE_DIR

API = "https://api.tvmaze.com"
MIN_INTERVAL = 0.55  # seconds between requests
_last_request = 0.0


def get_json(session: requests.Session, url: str, params=None):
    """GET with rate limiting and retries. Returns parsed JSON, or None on 404."""
    global _last_request
    for attempt in range(5):
        wait = MIN_INTERVAL - (time.time() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.time()
        try:
            resp = session.get(url, params=params, timeout=30)
        except requests.RequestException as err:
            print(f"    network error ({err}), retrying")
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 404:
            return None
        if resp.status_code == 429:  # rate limited: back off and retry
            time.sleep(2 ** attempt * 2)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Giving up on {url} after 5 attempts")


def fetch_one(session: requests.Session, imdb_id: str) -> dict:
    """Look up one series by IMDb id and return its TVmaze record (or a not-found marker)."""
    show = get_json(session, f"{API}/lookup/shows", params={"imdb": imdb_id})
    if show is None:
        return {"not_found": True}
    return get_json(session, f"{API}/shows/{show['id']}",
                    params=[("embed[]", "seasons"), ("embed[]", "crew")])


def choose_series() -> list[str]:
    """Fetch exactly the series that made it into the season table."""
    path = PROCESSED_DIR / "seasons.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/build_season_table.py` first.")
    seasons = pd.read_csv(path, usecols=["series_id"])
    return seasons["series_id"].drop_duplicates().tolist()


def fetch_all(series_ids: list[str]) -> None:
    TVMAZE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    todo = [s for s in series_ids if not (TVMAZE_CACHE_DIR / f"{s}.json").exists()]
    print(f"{len(series_ids) - len(todo):,} already cached, {len(todo):,} to fetch "
          f"(about {len(todo) * 2 * MIN_INTERVAL / 60:.0f} min)")
    with requests.Session() as session:
        session.headers["User-Agent"] = "COMP3106-course-project (tv ratings research)"
        for i, imdb_id in enumerate(todo, 1):
            record = fetch_one(session, imdb_id)
            # Write to a temp file then rename, so an interrupted run never leaves a broken file.
            tmp = TVMAZE_CACHE_DIR / f"{imdb_id}.json.part"
            tmp.write_text(json.dumps(record), encoding="utf-8")
            tmp.rename(TVMAZE_CACHE_DIR / f"{imdb_id}.json")
            if i % 50 == 0 or i == len(todo):
                print(f"  {i:,}/{len(todo):,}")


def strip_html(text):
    """TVmaze summaries are HTML, e.g. '<p>A <b>show</b> about...</p>'."""
    if not text:
        return None
    plain = html.unescape(re.sub(r"<[^>]+>", " ", text))
    plain = " ".join(plain.split())  # collapse runs of whitespace
    return plain or None


def parse_cache() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn all cached JSON files into a series table and a season table."""
    series_rows, season_rows = [], []
    for path in sorted(TVMAZE_CACHE_DIR.glob("*.json")):
        imdb_id = path.stem
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("not_found"):
            continue
        series_rows.append({
            "series_id": imdb_id,
            "tvmaze_id": rec.get("id"),
            "status": rec.get("status"),  # e.g. "Ended", "Running", "To Be Determined"
            "summary": strip_html(rec.get("summary")),
            "tvmaze_genres": ",".join(rec.get("genres") or []),
            "premiered": rec.get("premiered"),
            "ended": rec.get("ended"),
        })
        for s in rec.get("_embedded", {}).get("seasons", []):
            season_rows.append({
                "series_id": imdb_id,
                "season": s.get("number"),
                "premiere_date": s.get("premiereDate"),
                "end_date": s.get("endDate"),
                "episode_order": s.get("episodeOrder"),
            })
    series = pd.DataFrame(series_rows, columns=["series_id", "tvmaze_id", "status", "summary",
                                                "tvmaze_genres", "premiered", "ended"])
    seasons = pd.DataFrame(season_rows, columns=["series_id", "season", "premiere_date",
                                                 "end_date", "episode_order"])
    for col in ["premiered", "ended"]:
        series[col] = pd.to_datetime(series[col], errors="coerce")
    for col in ["premiere_date", "end_date"]:
        seasons[col] = pd.to_datetime(seasons[col], errors="coerce")
    seasons["season"] = pd.to_numeric(seasons["season"], errors="coerce").astype("Int64")
    seasons["episode_order"] = pd.to_numeric(seasons["episode_order"],
                                             errors="coerce").astype("Int64")
    return series, seasons


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch TVmaze data for the series in seasons.csv.")
    parser.add_argument("--limit", type=int, default=None,
                        help="fetch at most this many series (for a quick test)")
    parser.add_argument("--parse-only", action="store_true",
                        help="skip fetching and rebuild the tables from the cache")
    args = parser.parse_args()

    if not args.parse_only:
        ids = choose_series()[: args.limit]
        fetch_all(ids)

    series, seasons = parse_cache()
    found = series["series_id"].nunique()
    total = len(list(TVMAZE_CACHE_DIR.glob("*.json")))
    print(f"Matched {found:,} of {total:,} cached series on TVmaze")
    save_table(series, "tvmaze_series")
    save_table(seasons, "tvmaze_seasons")
    return 0


if __name__ == "__main__":
    sys.exit(main())