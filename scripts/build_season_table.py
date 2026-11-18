# builds data/processed/seasons.csv from the imdb files in data/raw/
# run from the project folder: python scripts/build_season_table.py

import os
import sys

sys.path.append("src")
from season_table import load_tsv, build_season_table

SAMPLE = None  # set to a number like 500 to only use that many random shows (faster for testing)

print("loading files...")
episodes = load_tsv("data/raw/title.episode.tsv.gz")
ratings = load_tsv("data/raw/title.ratings.tsv.gz")
basics = load_tsv("data/raw/title.basics.tsv.gz", cols=["tconst", "titleType", "startYear"])

if SAMPLE:
    shows = episodes["parentTconst"].drop_duplicates().sample(SAMPLE, random_state=0)
    episodes = episodes[episodes["parentTconst"].isin(shows)]

seasons = build_season_table(episodes, ratings, basics)

os.makedirs("data/processed", exist_ok=True)
seasons.to_csv("data/processed/seasons.csv", index=False)
print("saved to data/processed/seasons.csv")
