# Modupe's parts, condensed for the final report

Each block below is labelled with the report section it belongs in. Together they take about
3 pages, which leaves room for everyone else's parts within the 10-page limit. The full version,
with more detail, stays in `report/modupe.md` in the repo.

---

## → 2. Statement of contributions (Modupe's line)

**Modupe Bamiduro** built the data pipeline: downloading and filtering the IMDb files, fetching
and caching TVmaze data, and building the pre-airing content features (gap, crew turnover,
genres, plot summaries), set up the shared data snapshot and series split that all models use,
wrote the evaluation code (paired bootstrap, ablation of the content features, error
analysis by genre and by seasons aired, and the analysis of the largest errors), and wrote the
corresponding parts of the report.

*(The group should add one line each for Divine and Kuro, then state whether everyone made a
significant and approximately equal contribution, as the instructions require.)*

---

## → 4. Methods: Dataset (data sources and content features)

**Sources.** We use the IMDb Non-Commercial Datasets [IMDb] for season structure, episode ratings
and votes, genres and crew, and the TVmaze API [TVmaze] for plot summaries, series status and
season dates. The two are joined by IMDb identifier. The IMDb files have tens of millions of
rows, so they are read in chunks and filtered to TV series and mini-series. TVmaze is queried
once per series with rate limiting and a local cache. TVmaze matched 3,261 of the 3,541 series
in the season table (92.1%).

**Content features.** For each season s we compute features that are known before it airs. To
predict season N+1, the models use season N+1's features together with the ratings of seasons
1..N.
- *Gap*: time from the end of season s−1 to the start of season s, in years. We use TVmaze dates
  when available and IMDb's whole years otherwise. Negative gaps (bad dates, 81 seasons) are set
  to missing.
- *Director and writer turnover*: the share of season s's directors (writers) who did not work on
  season s−1, and the number of each. Left missing when either season has no credits.
- *Genres* (IMDb), *plot summary* (TVmaze, as TF-IDF reduced with truncated SVD) and *episode
  count* (from the season table).

| Feature (seasons after season 1) | Coverage |
|---|---|
| Gap | 99.5% (88.5% from TVmaze dates, the rest from IMDb years) |
| Director / writer turnover | 87.5% / 84.8% |
| Plot summary | 91.1% of series |

**One shared snapshot.** IMDb updates its files daily, so tables built on different days differ
(19,051 vs 19,068 seasons in our case), which would give each group member a different test set.
All results therefore use one committed snapshot (IMDb files of 2026-11-22, TVmaze data of
2026-11-23) and one committed series split.

---

## → 4. Methods: Validation strategy (bootstrap, ablation, error analysis)

**Paired bootstrap.** Differences between our models are small (often under 0.01 MAE), so we test
whether they are larger than chance. Two models' predictions on the same test examples are
matched by (series, target season). In each of 2,000 rounds we draw test *series* with
replacement, recompute both models' MAE on the drawn series and record the difference. The 2.5th
and 97.5th percentiles give a 95% confidence interval; if it excludes 0, the difference is
unlikely to be chance. We resample whole series rather than single examples because examples
from the same show are correlated, and resampling examples would make the intervals too narrow.

**Ablation.** Starting from M1's rating features, we add one content group at a time (genre, plot
text, crew turnover, episode count, gap), retrain, and compare each version with M1 using the
paired bootstrap. We run this with ridge regression and with gradient boosting, on both the
validation and test splits. As in M2, models predict the change from the previous season's
rating, which is then added back.

**Error analysis.** On the test split we break down M0, M1 and M2's error by genre and by the
number of seasons already aired, and we examine the largest M2 errors by hand.

---

## → 5. Results: Quantitative

All numbers in this section come from one run of `scripts/report_numbers.py` (Python 3.14.10,
scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5). Other library versions can change the results
in the third or fourth decimal place.

Test split: 1,809 examples from 501 series, after the filters. Gradient boosting, predicting the
change from the previous season.

**Table A.** Paired bootstrap comparisons (MAE, 95% interval of the difference).

| Comparison | MAE | Difference | 95% interval |
|---|---|---|---|
| M0 → M1 | 0.2684 → 0.2586 | −0.0098 | [−0.0151, −0.0039] |
| M1 → M2 | 0.2586 → 0.2581 | −0.0005 | [−0.0029, 0.0019] |
| M0 → M2 | 0.2684 → 0.2581 | −0.0103 | [−0.0155, −0.0048] |

M1 improves on M0 by about 3.7%, and the interval excludes 0. M2 does not improve on M1: its
MAE is 0.0005 lower, but the interval includes 0. Removing the plot text from M2 also makes no
significant difference ([−0.0014, 0.0012]).

**Table B.** Ablation: each content group added to M1 on its own (base MAE 0.2593).

| Added to M1 | MAE | Difference | 95% interval |
|---|---|---|---|
| Genre | 0.2590 | −0.0003 | [−0.0012, 0.0006] |
| Plot text | 0.2581 | −0.0011 | [−0.0031, 0.0007] |
| Crew turnover | 0.2581 | −0.0012 | [−0.0034, 0.0009] |
| Episode count | 0.2589 | −0.0004 | [−0.0020, 0.0012] |
| Gap | 0.2594 | +0.0002 | [−0.0020, 0.0025] |
| All groups | 0.2581 | −0.0012 | [−0.0037, 0.0013] |

No group changes MAE by more than about 0.001, and every interval includes 0. The same holds for
ridge regression and on the validation split.

---

## → 5. Results: Qualitative

**By genre.** Unscripted shows are hardest to predict: talk shows (M2 MAE 0.49), horror (0.33),
reality TV (0.33) and game shows (0.32). The easiest are Western (0.12), mystery (0.19), history
(0.20) and crime (0.22). (Genres with at least 30 test examples.)

**By seasons already aired.** The error is U-shaped:

| Seasons aired | 2 | 3 | 4–5 | 6–9 | 10+ |
|---|---|---|---|---|---|
| M2 MAE | 0.278 | 0.233 | 0.232 | 0.245 | 0.302 |

It is highest with little history and for long-running shows, and lowest in between.

**Largest misses.** The worst 5% of examples account for 23% of M2's total error. Examples we
checked by hand (all among the 30 largest of 1,809):
- *Survivor*, season 41 (40 seasons rated 7.0–8.3 → 5.93; M2 predicted 8.00): relaunched after a
  pandemic break as a "new era" with a shorter game and many new twists.
- *Project Runway*, season 21 (20 seasons rated 6.6–7.5 → 4.8; M2 7.21): moved networks with a
  returning host and a new judge.
- *Vanderpump Rules*, season 12 (11 seasons rated 6.9–8.1 → 5.63; M2 7.02): rebooted with an
  entirely new cast.
- *Sex Education*, season 4 (8.2, 8.1, 8.4 → 6.9; M2 8.10): final season in a new setting, with
  several main cast members gone and an entirely new directing team (director turnover 1.0).
- *Danger Force*, season 4 (6.4, 7.3, 8.0 → 5.3; M2 7.63): IMDb splits the show into four seasons
  where the official listing has three, so the season dates were inconsistent and the gap came
  out as −4 years. This example exposed a bug: 81 seasons in 55 shows had negative IMDb gaps,
  which we now treat as missing. All results above use the corrected data.

Four of the five are seasons where the show was relaunched or reshaped, usually after a long
break. None of these changes appear in past ratings, and our crew features either missed them or
were empty, since IMDb lists no directors or writers for most reality shows.

---

## → 6. Discussion: Limitations and future work (Modupe's points)

- **Ratings are current, not historical.** IMDb ratings keep changing as people vote, so a
  season's rating may differ from its rating right after it aired.
- **Series-level descriptors may leak.** Genres and plot summaries are today's versions and
  describe the whole show, not the season. The ablation shows they add almost nothing anyway.
- **IMDb's season numbering is not always official**, which can make a season's dates and
  episode count wrong (e.g. Danger Force).
- **No cast turnover.** Several large misses were seasons with a new cast. We already download
  the cast list, so a "share of new main cast" feature is a natural next step. It would also help
  reality shows, where crew credits are usually missing.
- **One data snapshot.** Results come from one IMDb download and one TVmaze fetch.

---

## → 6. Discussion: Implications (draft, for the group to adjust)

Past ratings carry almost all of the predictable signal: a model using only them beats the
naive baseline, but the pre-airing content we can measure adds nothing detectable. The largest
errors come from relaunches, cast changes and format changes, which are announced before a
season airs but are not captured by genre, plot summary, episode count or crew data. Predicting
these collapses would need features that describe what changed about the show, not what the
show is.