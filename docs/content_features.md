# Content features: choices for the report

Code: `src/content_features.py`. Run `python3 -m src.content_features` from the project folder,
after `scripts/build_season_table.py`, `src.load_imdb` and `src.fetch_tvmaze`.
Output: `data/processed/content_features.csv`, one row per (series_id, season), the same keys
as `seasons.csv`. To predict season N+1, use season N+1's row here (known before it airs)
with the ratings of seasons 1..N.

| Feature | Definition | Source |
|---|---|---|
| `gap_years` | Start of season s minus end of season s-1, in years | TVmaze dates; IMDb years if TVmaze has none |
| `gap_source` | Which source the gap came from | |
| `director_turnover` | Share of season s's directors who did not direct in season s-1 | IMDb title.crew |
| `writer_turnover` | Same for writers | IMDb title.crew |
| `n_directors`, `n_writers` | Distinct directors / writers in season s | IMDb title.crew |
| `genre_<name>` | 1 if IMDb lists the genre for the series | IMDb title.basics |
| `summary` | Plot summary, HTML removed (for TF-IDF in M2) | TVmaze |
| `tvmaze_status` | Ended, Running, To Be Determined... (for the continuation classifier) | TVmaze |

The episode count is not repeated here. It is `n_episodes` in `seasons.csv`.

Choices:
- **Season 1** has no previous season, so its gap and turnover are empty.
- **Missing credits.** If season s or s-1 has no directors (or writers) listed, turnover is
  left empty rather than set to 0 or 1.
- **Negative TVmaze gaps** (overlapping or bad dates) are treated as missing and fall back to IMDb.
- **IMDb gaps** are whole years only, so they are coarser than TVmaze gaps.

## Full-data run (IMDb files downloaded 2026-11-22, TVmaze fetched 2026-11-23)

3,541 series, 19,068 seasons (15,527 after season 1).

| | Coverage |
|---|---|
| Series matched on TVmaze | 3,261 of 3,541 (92.1%) |
| Series with a plot summary | 91.1% |
| Seasons with `director_turnover` (after season 1) | 87.5% |
| Seasons with `writer_turnover` (after season 1) | 84.8% |
| Seasons with `gap_years` (after season 1) | 100% (13,745 from TVmaze, 1,782 from IMDb) |

Limitations for the report:
- Plot summaries, genres and TVmaze status are current versions, not snapshots from before
  each season aired, so they may reflect later seasons. M2 is reported with and without them.
- About 8% of series are not on TVmaze, so they have no summary or status.