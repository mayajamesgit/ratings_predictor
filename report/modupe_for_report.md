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
---
---

# Divine's parts, condensed for the final report

Same format as above: each block is labelled with the report section it belongs in. The full
version, with more detail, stays in `report/divine.md`.

---

## → 2. Statement of contributions (Divine's line)

**Divine Jojolola** built the season-level table (joining IMDb episodes to their ratings,
dropping low-vote episodes and handling missing season numbers, specials, year-numbered seasons
and gaps), added the example filters for long-season shows and seasons still airing, built M2
(ratings plus content features and plot text), built the continuation classifier, built the interactive
demo, and wrote the corresponding parts of the report.

---

## → 4. Methods: Dataset (season table and filters)

**Season table.** IMDb only rates episodes, so we join each episode to its rating and average
them into one rating per season. Episodes with fewer than **20 votes** are dropped first, because
a handful of votes gives a noisy rating. A season needs at least 2 rated episodes, and a show
needs at least 3 seasons (the smallest example is seasons 1–2 → season 3). The episode count
includes unrated episodes, since it should be known before the season airs.

The IMDb data needed some cleaning:
- Episodes with no season number (about 2.1 million) are dropped. Specials don't get a season
  number, so this also removes them.
- Talk shows numbered by year (e.g. "season 2019") aren't real seasons, so those shows are dropped
  (37 shows).
- If a season is missing after filtering (e.g. seasons 1, 2 and 4 are left), the show is cut at
  the gap, because the models need an unbroken run of seasons.

The shared table has 3,541 series and 19,068 seasons.

**Example filters.** Two kinds of examples are removed after they're built, so the season table
and the shared split stay the same for everyone:
- Shows with any season over 50 episodes (daily shows and soaps): 128 shows, 714 examples.
- Examples whose target season started in 2026, since it may still be airing: 340 examples.

This leaves 10,932 examples (7,497 train, 1,626 validation, 1,809 test).

---

## → 4. Methods: M2 (ratings and content)

M2 uses M1's six rating features (from the shared `rating_features`, so both models start from
the same numbers) plus season N+1's content features: episode count, gap since the previous
season, director and writer turnover, number of directors and writers, and genres. The plot
summary is turned into 20 numbers with TF-IDF and truncated SVD, fitted on training series only.

We train ridge regression and gradient boosting, tuned with 5-fold cross-validation grouped by
series on the training set. Like M1, the model predicts the change from the previous season's
rating, which is then added back. Ridge vs gradient boosting is picked on validation MAE, and
gradient boosting won. M2's results are in Table A: it does not improve on M1.

---

## → 4. Methods: Continuation classifier (optional objective 4)

**Question.** After season N, does the show get another season? There is one example per show
after each season from season 2 on, using the ratings of seasons 1 to N.

**Labels.**
- 1 (continued) if IMDb lists a season after N.
- 0 (ended) if TVmaze says the show has ended and N was its last season.
- Skipped if the show is running, "To Be Determined" or not on TVmaze, and N is its latest
  season, because the answer isn't known yet.

At first it looked like skipping the latest season would just push the same problem back to the
season before it. It doesn't: for a show with 4 seasons, the answers after seasons 1, 2 and 3 are
all known to be "continued", because seasons 2, 3 and 4 aired. Only the answer after season 4 is
unknown. The side effect is that running shows only ever give "continued" examples.

**Checking the real last season.** The season table stops some shows early (at a gap or a
low-vote season). If a show ran 8 seasons but the table stops at 5, using the table would label it
"ended after season 5", which is wrong. Putting the low-vote seasons back would bring back the
noisy ratings we removed. Instead, the label checks IMDb's full episode list to see whether the
next season exists, while the inputs still only use ratings from the season table. This fixed
**665 labels**: 213 ended shows that would have been labelled "ended" too early, and 452 other
shows that would have been skipped.

**Setup.** Long-season shows are left out (same rule as the filters), and we use the shared split.
That gives 9,741 / 2,116 / 2,290 train / validation / test examples, 16% of them "ended".
Inputs are the six rating features, the number of seasons so far, episodes in season N, genres,
and the log of season N's total votes. We train logistic regression and gradient boosting with
balanced class weights, so the models don't just predict "continued" every time, and tune them
on AUC with grouped cross-validation. We report AUC and F1 (threshold 0.5).

---

## → 5. Results: Continuation classifier

**Table C.** Continuation classifier, test split (2,290 examples, 329 ended).

| Inputs | Model | AUC | F1 (ended) | F1 (continued) |
|---|---|---|---|---|
| Ratings | Logistic regression | 0.665 | 0.324 | 0.758 |
| Ratings | Gradient boosting | 0.779 | 0.374 | 0.714 |
| Ratings + genres | Logistic regression | 0.707 | 0.343 | 0.724 |
| Ratings + genres | Gradient boosting | 0.816 | 0.430 | 0.771 |
| Ratings + genres + votes | Logistic regression | 0.706 | 0.352 | 0.731 |
| Ratings + genres + votes | Gradient boosting | **0.822** | **0.440** | **0.798** |

Gradient boosting does much better than logistic regression (AUC 0.82 vs 0.71), so the
relationship isn't linear. Genres help the most, and votes add a little. Shows that end are still
hard to catch (F1 0.44): many end with good ratings, for reasons that aren't in the data, such as
budget or the story being finished.

**Calibration.** Balanced class weights make the predicted chances too low (the model behaves as
if half of all shows end): when it said about 30%, 69% of those shows continued. The ranking is
unaffected, so we fix the chances with isotonic regression fitted on out-of-fold predictions from
the training series. On the test set the average chance goes from 64% to 85% (real rate 86%),
the Brier score from 0.172 to 0.103, and AUC stays at 0.82. The demo shows the calibrated chance.

---

## → 6. Discussion: Limitations (Divine's points)

- **Votes are current too.** Shows that kept going may have gained votes on older seasons later,
  so the votes feature could make the classifier look a bit better than it really is.
- **Running shows only give "continued" examples** in the classifier.
- **Episode list date.** The classifier's last-season check uses an IMDb download from Nov 18,
  while the shared snapshot is from Nov 22. They're four days apart, so the effect should be tiny.
- **Filters came after the split.** The long-season and still-airing rules were decided after the
  shared split was made, so they're applied as a filter step instead of in the season table.
