# Continuation classifier

Question: after season N, does the show get another season?

Code is in `src/continuation.py`. Run `python3 -m src.continuation` from the project folder (takes about a minute). It needs `data/raw/title.episode.tsv.gz`. It saves `continuation_predictions.csv` and `continuation_metrics.json` in `data/processed/`.

## How the labels work

We make one example for each show after each season, starting from season 2. The inputs are the ratings of seasons 1 to N.

- If IMDb has a season after N, the label is **1 (continued)**.
- If the show has ended (according to TVmaze) and N was its last season, the label is **0 (ended)**.
- If the show is still running, TBD, or not on TVmaze, and N is its latest season, we **skip it** because we don't know the answer yet. Earlier seasons of these shows are still fine, since we know the next season came out.

We check the last season using IMDb's full episode list, not `seasons.csv`. That's because `seasons.csv` stops some shows early (if a season had a gap or too few votes). For example, if a show ran 8 seasons but our table stops at 5, using the table would say the show ended after season 5, which isn't true. Checking IMDb fixed **665 labels**: 213 ended shows that would have been labelled wrong, and 452 other shows that would have been skipped.

We only use IMDb to check whether the next season exists. The ratings we use as inputs still come from `seasons.csv`.

We left out the long-season shows (any season over 50 episodes, same as `filters.py`), which is 128 shows. We used the shared split.

| | Examples | Ended |
|---|---|---|
| Train | 9,741 | 1,541 |
| Validation | 2,116 | 341 |
| Test | 2,290 | 329 |

538 examples were skipped because we don't know the answer yet.

## Inputs

- **Ratings**: the six rating features from `rating_features.py` (same as M1), plus how many seasons the show has had and how many episodes season N had.
- **Genres**: from IMDb.
- **Votes**: total votes for season N (on a log scale), as a rough measure of how popular the show is.

## Models

We tried logistic regression and gradient boosting. Only about 16% of examples are "ended", so both models use `class_weight="balanced"` to stop them from just guessing "continued" every time. We picked the settings with 5-fold cross validation on the train set, grouped by show.

We report AUC and F1. AUC is how well the model ranks shows that continued above shows that ended (0.5 is random, 1 is perfect). F1 is shown for both classes, but "ended" is the one that matters more since it's the harder one to catch.

## Results (test set)

| Inputs | Model | AUC | F1 (ended) | F1 (continued) |
|---|---|---|---|---|
| Ratings | Logistic regression | 0.665 | 0.324 | 0.758 |
| Ratings | Gradient boosting | 0.779 | 0.374 | 0.714 |
| Ratings + genres | Logistic regression | 0.707 | 0.343 | 0.724 |
| Ratings + genres | Gradient boosting | 0.816 | 0.430 | 0.771 |
| Ratings + genres + votes | Logistic regression | 0.706 | 0.352 | 0.731 |
| Ratings + genres + votes | Gradient boosting | **0.822** | **0.440** | **0.798** |

Validation results are in `continuation_metrics.json` and look about the same.

## What we found

- Gradient boosting did a lot better than logistic regression (AUC 0.82 vs 0.71).
- Adding genres helped a lot. Adding votes helped a little.
- Catching shows that end is still hard (F1 around 0.44). A lot of shows end even when their ratings are good, for reasons we can't see in the data, like budget or the story being finished.

## Fixing the chances (calibration)

When I looked at the demo, the "chance of another season" numbers seemed really low, even for shows that clearly kept going. It turns out `class_weight="balanced"` makes the model act like half of all shows end, so every chance gets pulled down. For example, when it said about 30%, around 69% of those shows actually continued.

The model was still good at *ranking* shows (which is what AUC measures), only the percentages were off. So I added a step that fixes the numbers: isotonic regression learns "when the model says X, the real rate is Y". To not cheat, it learns this from out-of-fold predictions on the train set only. The fixed number is the `chance` column in `continuation_predictions.csv`, and it's what the demo shows. The results table above doesn't change.

| Test set | Before | After |
|---|---|---|
| Average chance | 64% | 85% |
| Shows that really continued | 86% | 86% |
| Brier score (lower is better) | 0.172 | 0.103 |
| AUC | 0.822 | 0.821 |

## Limitations

- Votes and genres are what IMDb shows today, not what they were when the show was renewed or cancelled. Shows that kept going may have gotten more votes later, which could make the model look a bit better than it really is.
- Shows that are still running can only give "continued" examples, never "ended".
- I used my own IMDb download (Nov 18) for the episode list, and `seasons.csv` was built from the group's download (Nov 22). They're only 4 days apart, so it shouldn't matter much.
