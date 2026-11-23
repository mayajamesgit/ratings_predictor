# ratings_predictor
Predicting Next-Season TV Ratings from Past Ratings and Pre-Airing Content.
COMP 3106 A, Fall 2026. Modupe Bamiduro, Divine Jojolola, Kuro Gboun.

## Setup
```bash
pip install -r requirements.txt
```

## Getting the data
Run every command from the project folder, in this order. Data is never committed.

```bash
python3 -m src.download_imdb             # IMDb files into data/raw/ (~1.5 GB)
python3 scripts/build_season_table.py    # data/processed/seasons.csv (see docs/season_table.md)
python3 -m src.load_imdb                 # crew and cast tables for content features
python3 -m src.fetch_tvmaze              # TVmaze summaries, status, season dates (~1 hour, resumable)
```

## Data sources
- IMDb Non-Commercial Datasets (developer.imdb.com/non-commercial-datasets), personal and non-commercial use only.
- TVmaze API (tvmaze.com/api), CC BY-SA 4.0. Data from TVmaze.
