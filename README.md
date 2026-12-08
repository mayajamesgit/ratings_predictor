# ratings_predictor
Predicting Next-Season TV Ratings from Past Ratings and Pre-Airing Content.
COMP 3106 A, Fall 2026. Modupe Bamiduro, Divine Jojolola, Kuro Gboun.

## Setup
```bash
pip install -r requirements.txt
```

## Getting the data
Run every command from the project folder, in this order. Raw data is never committed.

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

Run the baseline from the project folder using the shared season table and split.

```bash
python3 -m src.examples shared/seasons.csv --series-split splits/series_split.csv
```

Each example uses the mean ratings of seasons 1 through N to predict season N+1.
M0 predicts the rating of season N. The command applies the same forecast filters
as M1 and M2 before writing `series_split.csv`,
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

## Models

Run from the project folder after copying the shared data into `data/processed/`.

```bash
python3 -m src.m1             # M1: ratings only -> shared/m1_predictions.csv
python3 -m src.m2             # M2: ratings + content -> data/processed/m2_predictions.csv, m2_metrics.json
python3 -m src.continuation   # continuation classifier -> data/processed/continuation_predictions.csv, continuation_metrics.json
```

Choices and results for each model are in `docs/` (`m2.md`, `continuation.md`).

## Demo

An interactive demo: pick a show from the validation or test set and see its past seasons and
what M0, M1 and M2 predicted for each season, plus the continuation classifier's chance of
another season.

Run these from the project folder, in order:

1. Install the packages (only needed once, or after `requirements.txt` changes):
   ```bash
   pip install -r requirements.txt
   ```
2. Copy the shared data into `data/processed/`:
   ```bash
   mkdir -p data/processed
   cp shared/*.csv data/processed/
   ```
3. Make the M2 predictions (about 30 seconds). The demo needs this.
   ```bash
   python3 -m src.m2
   ```
4. Make the continuation predictions (about a minute). This one is optional; without it the
   demo just skips the "Will it get another season?" part. It needs
   `data/raw/title.episode.tsv.gz`, so run `python3 -m src.download_imdb` first if you don't have it.
   ```bash
   python3 -m src.continuation
   ```
5. Start the demo:
   ```bash
   streamlit run demo.py
   ```
   It opens in your browser at http://localhost:8501. Press Ctrl + C in the terminal to stop it.

If you get `streamlit: command not found`, activate your virtual environment first (for example
`source .venv/bin/activate`), or run `pip install -r requirements.txt` again.

M1's predictions (`shared/m1_predictions.csv`) and the show names (`shared/show_names.csv`, made
with `python3 scripts/make_show_names.py`) are already committed, so you don't need to make them.

## Evaluation

```bash
# paired bootstrap: is model B's MAE really lower than model A's? (test split by default)
python3 -m src.evaluation compare data/processed/m0_predictions.csv m0_prediction shared/m1_predictions.csv m1_prediction
python3 -m src.evaluation compare shared/m1_predictions.csv m1_prediction data/processed/m2_predictions.csv m2_prediction

python3 -m src.ablation        # adds each content feature group to M1 -> data/processed/ablation_results.csv
python3 -m src.error_analysis  # error by genre and seasons aired, largest misses -> data/processed/error_*.csv, largest_misses.csv
python3 -m src.sensitivity     # temporal and five-season M0/M1 checks -> data/processed/sensitivity_metrics.json
```

The bootstrap resamples whole series (2,000 rounds), because seasons of the same show are not
independent. A 95% interval that excludes 0 means the difference is unlikely to be chance.
Run `src.examples` first, since the comparisons need `m0_predictions.csv`.

The sensitivity command uses the committed data and predictions. The temporal
check defaults to a 2020 cutoff and tunes M1 using pre-cutoff targets only. The
five-season check scores the existing test predictions for shows with at least
five eligible seasons, including their earlier forecasts.

## Repository layout

```
src/       all code (data pipeline, examples and split, models, evaluation)
scripts/   build_season_table.py, report_numbers.py, make_show_names.py
tests/     unit tests
docs/      data and model choices for the report
report/    each member's report section
shared/    committed data snapshot, M1 predictions and show names
demo.py    the interactive demo
splits/    the shared train/validation/test split
```

## Tests

```bash
python3 -m unittest discover -s tests
```

## Data sources
- IMDb Non-Commercial Datasets (developer.imdb.com/non-commercial-datasets), personal and non-commercial use only.
- TVmaze API (tvmaze.com/api), CC BY-SA 4.0. Data from TVmaze.
