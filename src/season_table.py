import pandas as pd

# settings (mention these in the report)
MIN_VOTES = 20          # drop episodes with fewer votes than this
MIN_RATED_EPISODES = 2  # a season needs at least this many rated episodes
MIN_SEASONS = 3         # a series needs at least this many seasons


def load_tsv(path, cols=None):
    # imdb files use \N for missing values
    # (replace this with Person 1's loader once it's ready)
    return pd.read_csv(path, sep="\t", na_values="\\N", usecols=cols,
                       quoting=3, dtype=str, low_memory=False)


def build_season_table(episodes, ratings, basics):
    print("episodes at start:", len(episodes))

    # only keep episodes whose parent is a tv series or miniseries
    series_types = ["tvSeries", "tvMiniSeries"]
    series_ids = basics[basics["titleType"].isin(series_types)]["tconst"]
    episodes = episodes[episodes["parentTconst"].isin(series_ids)]

    # drop episodes with no season number
    episodes = episodes.copy()
    episodes["seasonNumber"] = pd.to_numeric(episodes["seasonNumber"], errors="coerce")
    print("episodes with no season number:", episodes["seasonNumber"].isna().sum())
    episodes = episodes[episodes["seasonNumber"].notna()]

    # drop season 0 (specials)
    print("season 0 episodes:", (episodes["seasonNumber"] == 0).sum())
    episodes = episodes[episodes["seasonNumber"] != 0]

    # some talk shows use the year as the season number (like season 2019)
    # those aren't real seasons so drop the whole show
    max_season = episodes.groupby("parentTconst")["seasonNumber"].max()
    year_shows = max_season[max_season >= 1900].index
    print("shows numbered by year:", len(year_shows))
    episodes = episodes[~episodes["parentTconst"].isin(year_shows)]
    episodes["seasonNumber"] = episodes["seasonNumber"].astype(int)

    # count ALL episodes per season, even unrated ones
    # (episode count is known before the season airs so it shouldn't depend on votes)
    episode_counts = episodes.groupby(["parentTconst", "seasonNumber"]).size()
    episode_counts = episode_counts.reset_index(name="n_episodes")

    # join episodes to their ratings
    rated = episodes.merge(ratings, on="tconst")
    rated["averageRating"] = rated["averageRating"].astype(float)
    rated["numVotes"] = rated["numVotes"].astype(int)
    print("episodes with a rating:", len(rated))

    # drop low vote episodes
    print("episodes under", MIN_VOTES, "votes:", (rated["numVotes"] < MIN_VOTES).sum())
    rated = rated[rated["numVotes"] >= MIN_VOTES]

    # average to one rating per season
    rated["rating_x_votes"] = rated["averageRating"] * rated["numVotes"]
    seasons = rated.groupby(["parentTconst", "seasonNumber"]).agg(
        mean_rating=("averageRating", "mean"),
        median_rating=("averageRating", "median"),
        n_rated_episodes=("averageRating", "count"),
        total_votes=("numVotes", "sum"),
        rating_x_votes=("rating_x_votes", "sum"),
    ).reset_index()
    seasons["weighted_rating"] = seasons["rating_x_votes"] / seasons["total_votes"]
    seasons = seasons.drop(columns="rating_x_votes")
    seasons = seasons.merge(episode_counts, on=["parentTconst", "seasonNumber"])

    # drop seasons with too few rated episodes
    print("seasons with too few rated episodes:", (seasons["n_rated_episodes"] < MIN_RATED_EPISODES).sum())
    seasons = seasons[seasons["n_rated_episodes"] >= MIN_RATED_EPISODES]

    # the model needs seasons 1, 2, 3, ... with no gaps
    # so if a show has seasons 1, 2, 4 we only keep 1 and 2
    seasons = seasons.sort_values(["parentTconst", "seasonNumber"])
    keep = []
    for show, group in seasons.groupby("parentTconst"):
        expected = 1
        for i, row in group.iterrows():
            if row["seasonNumber"] != expected:
                break
            keep.append(i)
            expected += 1
    print("seasons dropped because of a gap:", len(seasons) - len(keep))
    seasons = seasons.loc[keep]

    # keep shows with enough seasons
    season_counts = seasons.groupby("parentTconst").size()
    good_shows = season_counts[season_counts >= MIN_SEASONS].index
    print("shows with fewer than", MIN_SEASONS, "seasons:", len(season_counts) - len(good_shows))
    seasons = seasons[seasons["parentTconst"].isin(good_shows)]

    # first and last year each season aired (from the episodes' start years)
    years = episodes.merge(basics[["tconst", "startYear"]], on="tconst")
    years["startYear"] = pd.to_numeric(years["startYear"], errors="coerce")
    years = years.groupby(["parentTconst", "seasonNumber"])["startYear"].agg(["min", "max"]).reset_index()
    years.columns = ["parentTconst", "seasonNumber", "start_year", "end_year"]
    seasons = seasons.merge(years, on=["parentTconst", "seasonNumber"], how="left")

    seasons = seasons.rename(columns={"parentTconst": "series_id", "seasonNumber": "season"})
    seasons = seasons[["series_id", "season", "mean_rating", "weighted_rating", "median_rating",
                       "n_episodes", "n_rated_episodes", "total_votes", "start_year", "end_year"]]

    print("final:", seasons["series_id"].nunique(), "shows,", len(seasons), "seasons")
    return seasons
