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

## Examples and M0 baseline

After building `data/processed/seasons.csv`, run the baseline from the project folder.

```bash
python3 -m src.examples
```

Each example uses the mean ratings of seasons 1 through N to predict season N+1.
M0 predicts the rating of season N. The command writes `series_split.csv`,
`m0_predictions.csv` and `m0_metrics.json` to `data/processed/`. The default
split is approximately 70% train, 15% validation and 15% test by series, using
seed 42. It should be generated from the agreed season table.

Reruns reuse `series_split.csv` in the output directory. To use a copy shared by
the team, pass `--series-split PATH`. If the team agrees to replace the split,
run `python3 -m src.examples --regenerate-split`.

Use `build_examples` from `src.examples` to build regression inputs. Join the shared
`series_split.csv` by `series_id` for every model. Match predictions by
`(series_id, target_season)` when comparing model errors.

## Data sources
- IMDb Non-Commercial Datasets (developer.imdb.com/non-commercial-datasets), personal and non-commercial use only.
- TVmaze API (tvmaze.com/api), CC BY-SA 4.0. Data from TVmaze.
