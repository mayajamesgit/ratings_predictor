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
**Shared data.** So that everyone uses identical data, `shared/seasons.csv` and
`shared/content_features.csv` are committed (built from the IMDb files downloaded on
2026-11-22 and TVmaze data fetched on 2026-11-23). Copy them into `data/processed/`
instead of rebuilding:

    mkdir -p data/processed
    cp shared/*.csv data/processed/

Only rebuild them if the whole group agrees, because that changes the shared split.

## Examples and M0 baseline

After building `data/processed/seasons.csv`, run the baseline from the project folder
using the shared split:

```bash
python3 -m src.examples --series-split splits/series_split.csv
```

Each example uses the mean ratings of seasons 1 through N to predict season N+1.
M0 predicts the rating of season N. The command writes `series_split.csv`,
`m0_predictions.csv` and `m0_metrics.json` to `data/processed/`.

**Shared split.** `splits/series_split.csv` is committed to the repo so that everyone
trains and tests on exactly the same series. It assigns about 70% of series to train,
15% to validation and 15% to test, using seed 42, and was generated from the season
table built from the IMDb files downloaded on 2026-11-22. Every model (M0, M1, M2 and
the continuation classifier) must use this file. Do not regenerate it unless the whole
group agrees, because that changes the test set.

Use `build_examples` from `src.examples` to build regression inputs. Join
`splits/series_split.csv` by `series_id` for every model. Match predictions by
`(series_id, target_season)` when comparing model errors.

M1 and M2 can use the same ratings-only feature matrix:

```python
from src.examples import build_examples
from src.filters import filter_examples
from src.rating_features import rating_features

examples = build_examples(season_table)
examples = filter_examples(examples, season_table)
X_ratings = rating_features(examples)
```

The six columns, in order, are `last_rating`, `mean_rating`, `rating_trend`,
`rating_change`, `min_rating`, and `max_rating`. Trend is the least-squares
slope over the observed seasons. Change is the last rating minus the preceding
rating. The output retains the example index so M2 can align its content rows.

## Tests

```bash
python3 -m unittest discover -s tests
```

## Data sources
- IMDb Non-Commercial Datasets (developer.imdb.com/non-commercial-datasets), personal and non-commercial use only.
- TVmaze API (tvmaze.com/api), CC BY-SA 4.0. Data from TVmaze.
