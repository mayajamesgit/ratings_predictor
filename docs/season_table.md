# Season-level table: choices for the report

Code: `src/season_table.py`. Run `python scripts/build_season_table.py` from the project folder. Output: `data/processed/seasons.csv`, one row per (series, season).

| Choice | Value | Why |
|---|---|---|
| Minimum votes per episode | **20** | Episodes with very few votes have noisy ratings. |
| Minimum rated episodes per season | 2 | One episode is too thin to stand for a whole season. |
| Minimum seasons per series | 3 | Proposal requirement (need seasons 1..N with N ≥ 2, plus N+1). |
| Parent title types | tvSeries, tvMiniSeries | Excludes episodes of video games, etc. |
| Season target | `mean_rating` (plain mean of episode ratings) | As in the proposal. `weighted_rating` (vote-weighted) and `median_rating` are also kept for comparison. |

Messy cases:
- **No season number** → episode dropped.
- **Season 0** (specials, pilots) → dropped.
- **Year-numbered seasons** (e.g. talk shows with "season 2019") → whole series dropped.
- **Gaps** (e.g. seasons 1, 2, 4 left after filtering) → series cut at the first gap, because the model needs an unbroken 1..N run. A series that doesn't start at season 1 is dropped.
- **Unrated episodes** still count toward `n_episodes`, because the episode count is a pre-airing feature and shouldn't depend on later votes. `n_rated_episodes` is stored separately.

## Full-data run (IMDb files downloaded 2026-11-18)

| Step | Removed |
|---|---|
| Episodes in | 10,046,280 |
| No season number | 2,130,173 episodes |
| Season 0 | 0 (IMDb leaves specials unnumbered instead) |
| Year-numbered series | 37 series |
| Episodes with a rating | 880,894 kept of the rest |
| Under 20 votes | 400,367 episodes |
| Seasons with < 2 rated episodes | 6,455 seasons |
| Seasons after a gap | 1,935 seasons |
| Series with < 3 seasons | 16,699 series |
| **Result** | **3,537 series, 19,051 seasons, 11,977 (N → N+1) examples** |

Series length: 1,335 have 3 seasons, 729 have 4, 1,473 have 5 or more.

## Example filters (`src/filters.py`)

The season table is left as it is, because the shared split was made from it. Instead, `filter_examples(examples, seasons)` drops some examples after `build_examples`. Every model (M0, M1, M2) should call it right after `build_examples`.

| Rule | Why | Removed |
|---|---|---|
| Drop series with any season over **50 episodes** | Daily shows and soaps (491 seasons, 128 series) behave differently from normal series | 128 series, 714 examples |
| Drop examples whose target season started in **2026** | The season may still be airing, so its rating may be incomplete | 340 examples |

Counts are on `shared/seasons.csv` (IMDb download 2026-11-22). Examples go from 11,986 to **10,932** (3,307 series): 7,497 train, 1,626 validation, 1,809 test.

Effect on M0 (MAE / RMSE):

| Split | Before | After |
|---|---|---|
| Train | 0.286 / 0.452 | 0.276 / 0.436 |
| Validation | 0.282 / 0.433 | 0.273 / 0.419 |
| Test | 0.280 / 0.436 | 0.268 / 0.414 |

Run `python3 -m src.filters` to print the counts again.

The script prints how many rows each step removes.
