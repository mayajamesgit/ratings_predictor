# Season-level table: choices for the report

Code: `src/season_table.py` (`build_season_table`). Output: one row per (series, season).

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

Open points for the group:
- 490 seasons have over 50 episodes (daily shows, soaps). They may behave differently and could be filtered out.
- 353 seasons started in 2026 and may still be airing, so their ratings may be incomplete. Consider dropping a series' latest season if it's still airing.

`build_season_table(..., report={})` fills the dict with how many rows or series each step removed, for the data section of the report.
