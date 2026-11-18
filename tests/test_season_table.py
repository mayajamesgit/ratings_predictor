"""Tests on a tiny hand-made dataset that contains each messy case."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from season_table import build_season_table  # noqa: E402


def make_data():
    ep_rows, rating_rows, basics_rows = [], [], []

    def add(series, season, n, rating=8.0, votes=100, year=2010, start=0):
        for i in range(start, start + n):
            tid = f"{series}_s{season}_e{i}"
            ep_rows.append((tid, series, season, i + 1))
            if rating is not None:
                rating_rows.append((tid, rating + 0.1 * i, votes))
            basics_rows.append((tid, "tvEpisode", year))

    # good: 4 clean seasons, plus a season-0 special and an unnumbered episode
    for s in range(1, 5):
        add("good", s, 3, rating=7.0 + s * 0.1, year=2010 + s)
    add("good", 0, 2)
    add("good", None, 1)
    # short: only 2 seasons -> dropped
    for s in (1, 2):
        add("short", s, 3)
    # gap: seasons 1, 2, 4, 5 -> cut to 1-2 -> too short -> dropped
    for s in (1, 2, 4, 5):
        add("gap", s, 3)
    # gaplong: 1, 2, 3, 5 -> kept as 1-3
    for s in (1, 2, 3, 5):
        add("gaplong", s, 3)
    # yearly: talk show numbered by year -> dropped
    for s in (2019, 2020, 2021):
        add("yearly", s, 3)
    # lowvotes: season 3 only has low-vote episodes -> cut to 1-2 -> dropped
    add("lowvotes", 1, 3)
    add("lowvotes", 2, 3)
    add("lowvotes", 3, 3, votes=5)
    # unrated: season 2 has extra unrated episodes; they count in n_episodes
    for s in (1, 2, 3):
        add("unrated", s, 3)
    add("unrated", 2, 2, rating=None, start=3)

    series = ["good", "short", "gap", "gaplong", "yearly", "lowvotes", "unrated"]
    basics_rows += [(s, "tvSeries", 2010) for s in series]
    episodes = pd.DataFrame(ep_rows, columns=["tconst", "parentTconst", "seasonNumber", "episodeNumber"])
    ratings = pd.DataFrame(rating_rows, columns=["tconst", "averageRating", "numVotes"])
    basics = pd.DataFrame(basics_rows, columns=["tconst", "titleType", "startYear"])
    return episodes, ratings, basics


@pytest.fixture
def table():
    rep = {}
    out = build_season_table(*make_data(), report=rep)
    return out, rep


def test_kept_series(table):
    out, _ = table
    assert sorted(out["series_id"].unique()) == ["gaplong", "good", "unrated"]


def test_seasons_are_consecutive_from_one(table):
    out, _ = table
    for _, g in out.groupby("series_id"):
        assert list(g["season"]) == list(range(1, len(g) + 1))
    assert out.loc[out.series_id == "gaplong", "season"].max() == 3


def test_season_zero_and_missing_dropped(table):
    out, rep = table
    assert (out["season"] > 0).all()
    assert rep["dropped_season_0"] == 2
    assert rep["dropped_missing_season"] == 1
    assert rep["dropped_year_numbered_series"] == 1


def test_mean_rating_and_counts(table):
    out, _ = table
    row = out[(out.series_id == "good") & (out.season == 2)].iloc[0]
    assert row["mean_rating"] == pytest.approx(7.3)  # 7.2, 7.3, 7.4
    assert row["n_episodes"] == 3
    assert row["start_year"] == 2012


def test_unrated_episodes_counted_but_not_averaged(table):
    out, _ = table
    row = out[(out.series_id == "unrated") & (out.season == 2)].iloc[0]
    assert row["n_episodes"] == 5
    assert row["n_rated_episodes"] == 3


def test_threshold_is_a_parameter():
    # With min_votes=1 the low-vote season survives and the series is kept.
    out = build_season_table(*make_data(), min_votes=1)
    assert "lowvotes" in set(out["series_id"])
