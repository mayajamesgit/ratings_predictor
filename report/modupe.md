# Report section: Modupe

My parts of the project were the data pipeline (downloading IMDb, fetching TVmaze, building the
content features), the shared data and split that everyone uses, and the evaluation: the paired
bootstrap, the ablation of the content features, and the error analysis. Below I go through what
I did for each one, the problems I ran into, and what the results mean.

## 1. Data pipeline

### IMDb files

`src/download_imdb.py` downloads the five IMDb files we use (`title.basics`, `title.episode`,
`title.ratings`, `title.crew`, `title.principals`). It skips files that are already there and only
renames a file once the download has finished, so a half-downloaded file is never used.

`src/load_imdb.py` filters those files down to TV series and mini-series and saves smaller tables
(series, episodes, ratings, crew, cast). Some of the IMDb files have tens of millions of rows, so
it reads them in chunks of 2 million rows and keeps only the rows we need from each chunk. A few
details that mattered:
- IMDb writes missing values as `\N`. I made sure only `\N` counts as missing, because otherwise
  pandas turns a show actually called "NA" into a missing value.
- Some IMDb fields have stray quote characters, so the files are read without quote handling.
- I kept the same series types as the season table (tvSeries and tvMiniSeries), so the crew data
  covers every show in it. At first I only kept tvSeries, and a test on small fake data showed
  that mini-series were getting no crew or genres.

### TVmaze

`src/fetch_tvmaze.py` looks up every series in the season table on the TVmaze API by its IMDb id
and saves the plot summary, the status (Ended, Running, ...) and the start and end date of each
season. TVmaze allows about 20 requests every 10 seconds, so the script waits between requests,
backs off and retries when it gets rate limited, and saves each show to its own file as soon as
it's fetched. That way the fetch (about an hour) can be stopped and restarted without starting
over. TVmaze matched **3,261 of the 3,541 series (92.1%)**.

### Content features

`src/content_features.py` builds one row per (series, season), with the same keys as the season
table. Each row describes season s itself, so to predict season N+1 the models use season N+1's
row together with the ratings of seasons 1..N. Everything here is known before season N+1 airs.

- **Gap since the previous season**: start of season s minus end of season s−1, in years. I use
  TVmaze's exact dates when there are any, and IMDb's years otherwise (IMDb only has whole years,
  so it's coarser). Negative gaps mean bad dates, so they're treated as missing.
- **Director and writer turnover**: the share of season s's directors (or writers) who didn't work
  on season s−1. If either season has no credits listed, I leave it empty instead of pretending
  it's 0 or 1.
- **Number of directors and writers** in season s.
- **Genres** (from IMDb), the **plot summary** and the **TVmaze status** (used by the
  continuation classifier).

Coverage, for seasons after season 1:

| Feature | Seasons with a value |
|---|---|
| Gap since previous season | 99.5% (13,745 from TVmaze dates, 1,701 from IMDb years) |
| Director turnover | 87.5% |
| Writer turnover | 84.8% |
| Plot summary | 91.1% of series |

### Shared data and split

At one point each of us had built the season table from our own IMDb download. IMDb changes its
files every day, so my table had 19,068 seasons and Divine's had 19,051. That meant the shared
train/validation/test split (which comes from the season table) would have been different on each
of our computers, and we would have been testing our models on different shows. To fix this I
committed one copy of the data to the repo: `shared/seasons.csv` and `shared/content_features.csv`
(IMDb files downloaded 2026-11-22, TVmaze fetched 2026-11-23), and `splits/series_split.csv`
(3,541 series: 2,478 train, 531 validation, 532 test). Every model uses these files.

## 2. Paired bootstrap

The models' errors are very close to each other (MAE differences in the second or third decimal
place), so we needed a way to tell whether a difference is real or just luck in which shows ended
up in the test set. `src/evaluation.py` does a **paired bootstrap**:

1. Both models predict the same test examples, matched by (series, target season).
2. In each of 2,000 rounds, draw test **series** with replacement, recompute both models' MAE on
   the drawn series, and record the difference.
3. The middle 95% of those differences is the confidence interval. If it doesn't include 0, the
   difference is unlikely to be chance.

I resample whole series, not single examples, because examples from the same show are not
independent: if a show is unusually hard, all of its seasons are. Resampling single examples
would make the interval too narrow.

All numbers in this section come from one run of `scripts/report_numbers.py` (Python 3.14.10,
scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5). Other library versions can change the results
in the third or fourth decimal place.

Results on the test set (1,809 examples from 501 series, after the filters), gradient boosting
predicting the change from last season:

| Comparison | MAE | Difference | 95% interval |
|---|---|---|---|
| M0 → M1 | 0.2684 → 0.2586 | −0.0098 | [−0.0151, −0.0039] |
| M1 → M2 | 0.2586 → 0.2581 | −0.0005 | [−0.0029, 0.0019] |
| M0 → M2 | 0.2684 → 0.2581 | −0.0103 | [−0.0155, −0.0048] |
| M2 without → with plot text | | | includes 0 |

So **M1 is a real improvement on M0** (about 3.7%), but **M2 is not a real improvement on M1**:
adding all the content features lowers the error by only 0.0005 rating points, and the interval
includes 0.

## 3. Ablation

To see whether any single content feature group helps, even if all of them together don't,
`src/ablation.py` starts from M1's six rating features and adds one group at a time: genre, plot
text, crew turnover, episode count and gap. Each version is compared to M1 with the paired
bootstrap. I ran it with ridge and with gradient boosting, on both the validation and the test
split, using the same examples, filters and features as `src/m2.py`. Like M2, the models predict
the change from last season's rating and add it back. My first version predicted the rating
directly, and gradient boosting's base model came out noticeably worse than Divine's M1 (0.265
vs 0.259), which would have made the content features look more useful than they are.

Test split, gradient boosting (base MAE 0.2593):

| Added to M1 | MAE | Difference | 95% interval |
|---|---|---|---|
| Genre | 0.2590 | −0.0003 | [−0.0012, 0.0006] |
| Plot text | 0.2581 | −0.0011 | [−0.0031, 0.0007] |
| Crew turnover | 0.2581 | −0.0012 | [−0.0034, 0.0009] |
| Episode count | 0.2589 | −0.0004 | [−0.0020, 0.0012] |
| Gap | 0.2594 | +0.0002 | [−0.0020, 0.0025] |
| All groups | 0.2581 | −0.0012 | [−0.0037, 0.0013] |

**No group helps reliably.** In all four runs (two models × two splits), no group changes the MAE
by more than about 0.001, and every interval includes 0. The full tables are in
`data/processed/ablation_results.csv` after running the script.

This is the "null result" case from our proposal: the content we can know before a season airs
adds almost nothing to what the past ratings already say. One reason may be that the season's
rating mostly depends on things we can't see in advance (how good the writing turns out, or a
controversy), and another is that our genres and summaries describe the whole show, not the
specific season.

## 4. Error analysis

`src/error_analysis.py` looks at where the models go wrong on the test set, comparing M0, M1 and
M2 on the same rows.

### By genre

Unscripted shows are the hardest to predict:

| Genre | Test examples | M2 MAE |
|---|---|---|
| Talk show | 34 | 0.49 |
| Horror | 61 | 0.33 |
| Reality TV | 269 | 0.33 |
| Game show | 137 | 0.32 |
| ... | | |
| Crime | 452 | 0.22 |
| History | 73 | 0.20 |
| Mystery | 285 | 0.19 |
| Western | 30 | 0.12 |

(Only genres with at least 30 test examples. A show can be in several genres.) Talk shows are
also predicted too high on average (+0.18). A possible reason is that unscripted shows change
format, hosts and contestants from season to season, so the past seasons say less about the
next one.

### By seasons already aired

| Seasons aired before the target | Test examples | M2 MAE |
|---|---|---|
| 2 | 501 | 0.278 |
| 3 | 309 | 0.233 |
| 4–5 | 386 | 0.232 |
| 6–9 | 327 | 0.245 |
| 10+ | 286 | 0.302 |

The error is U-shaped. With only 2 seasons of history there's little to go on. It's lowest in the
middle, and it rises again for long-running shows, which can have late drops and revivals.

### Largest misses

The worst 5% of examples make up **23%** of M2's total error, so a small number of big surprises
matter a lot. Almost all of the largest misses are seasons whose rating suddenly dropped (or
jumped) far from the show's usual level, for example a show rated 8.4 and 8.7 whose third season
got 5.6, and a show that came back after a 12-year break and dropped from about 8 to 4.8. Several
of the worst seasons have only 2 or 3 episodes, so one or two badly rated episodes decide the
whole season's rating.

Looking at some of these by hand:

- **Sex Education, season 4** (8.2, 8.1, 8.4 → 6.9): every model predicted about 8.2–8.4. The
  final season moved to a new setting and lost several main cast members, and our data shows a
  completely new directing team (turnover 1.0) and 75% new writers. M2 predicted slightly lower
  than M0 (8.10 vs 8.4), but the crew change wasn't enough for it to foresee a 1.5-point drop.
- **Vanderpump Rules, season 12** (11 seasons between 6.9 and 8.1 → 5.63): M0 predicted 6.94 and
  M2 7.02. Season 12 was a reboot with an entirely new cast, with only Lisa Vanderpump returning,
  and viewers reacted poorly. None of our features could see this: it's a reality show, so IMDb
  lists no directors or writers and the crew turnover features were empty, and we don't have a
  cast turnover feature.
- **Survivor, season 41** (40 seasons between 7.0 and 8.3 → 5.93): M0 predicted 8.35 and M2 8.00.
  After a 1.4-year pandemic break, the show relaunched as a "new era", shortening the game from 39
  to 26 days and adding many new twists that fans criticized. The writers were unchanged
  (turnover 0.0), so nothing in our features signalled the format change.
- **Project Runway, season 21** (20 seasons between 6.6 and 7.5 → 4.8): M0 predicted 7.34 and M2
  7.21. After a 1.9-year break, the show moved from Bravo to Freeform/Disney+ with a returning
  host and a new judge, and its audience score on Rotten Tomatoes was 13%. IMDb lists no crew for
  these episodes, so the model saw none of these changes.
- **Danger Force, season 4** (6.4, 7.3, 8.0 → 5.3): M0 predicted 7.96 and M2 7.63. IMDb splits the
  show into 4 seasons, while the official listing has 3, so the season dates don't line up and our
  gap feature came out as −4 years. This example shows that some large errors come from IMDb's
  data rather than from the show itself.

Four of these five misses are seasons where the show was relaunched or reshaped (a new cast,
format, network or setting), usually after a long break. None of these changes appear in past
ratings, and our crew features either missed them or were empty for reality shows. The fifth
(Danger Force) comes from IMDb's season numbering, not the show.

The Danger Force example also exposed a bug: the content features dropped negative TVmaze gaps
but not negative IMDb ones. 81 seasons in 55 shows had a negative gap. I fixed that (negative
IMDb gaps are now treated as missing), rebuilt `shared/content_features.csv`, and reran every
result in this section on the corrected data. Sex Education is the 27th-largest miss of 1,809
after the fix, just outside the saved top 25, but still one of the clearest examples.

## 5. Limitations

- **Ratings are today's, not from when the season aired.** IMDb ratings keep changing as people
  vote, so a season's rating in our data may be different from what it was right after it aired.
- **Genres and summaries describe the whole show.** They are also current versions, so they may
  reflect later seasons. This is a small leak, but the ablation shows these features add almost
  nothing anyway.
- **About 8% of series are not on TVmaze**, so they have no summary or status, and their gaps
  come from IMDb's whole years only.
- **One data snapshot.** All results come from one IMDb download and one TVmaze fetch. Rerunning
  with newer files would change the numbers slightly.
- **IMDb's season numbering is not always the official one.** Some shows (like Danger Force) are
  split into seasons differently on IMDb, which can make a season's dates and episode counts wrong.
- **No cast turnover feature.** Several of the largest misses were seasons with a new cast
  (Vanderpump Rules, Sex Education). We already download the cast list (`cast.parquet`) but never
  turned it into a "share of new main cast" feature. This would be a natural next step, and it
  would also help reality shows, where IMDb usually lists no directors or writers.