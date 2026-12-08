# Kuro Gboun

## Contribution

Kuro Gboun implemented the next-season examples, series split generator, and
M0 baseline. He built the rating features shared by M1 and M2, trained and
evaluated M1, and ran the temporal and five-season evaluations.

## Methods

Each forecasting example uses a consecutive run of rated seasons from season 1
through season N, with N ≥ 2. The target is the mean episode rating of season
N+1. The shared filters remove shows with any season over 50 episodes and
forecasts whose target started in 2026 or later. This leaves 10,932 examples
from the committed IMDb snapshot. The primary split assigns whole series to
training, validation, or test with seed 42 and proportions of about 70%, 15%,
and 15%. All models use the same assignments. The filtered sets contain 7,497,
1,626, and 1,809 examples, respectively.

M0 predicts the last observed rating. M1 uses the last, mean, minimum, and
maximum ratings, the latest change, and the least-squares trend in rating
points per season. M1 predicts the change from season N to N+1 and
adds that prediction to the rating of season N. We tuned ridge regression
and histogram gradient boosting by MAE in five-fold cross-validation grouped
by series within the training set. The model with the lower validation MAE
was used for the primary test evaluation.

For the temporal evaluation, we trained on target seasons ending before 2020
and tested on target seasons starting in 2020 or later and ending by 2025.
We excluded examples with missing airing years, inconsistent order, or a
target spanning the cutoff. Earlier seasons of a test show could enter
training. A test forecast could use that show's earlier seasons once their
recorded end years were no later than the target's recorded start year. We
selected and refit M1 using pre-cutoff data only. The five-season check reused
the primary test predictions for shows with at least five eligible seasons,
including their season 3 and season 4 forecasts.

## Results

Errors are in IMDb rating points. The primary and five-season rows use the
committed held-out M1 predictions. The temporal model was tuned and refit on
7,620 forecasts from 2,324 series. Grouped cross-validation selected ridge
with alpha 100.

| Test evaluation | Series | Forecasts | M0 MAE | M0 RMSE | M1 MAE | M1 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Primary series split | 501 | 1,809 | 0.2684 | 0.4145 | 0.2586 | 0.3935 |
| Primary split, five or more seasons | 221 | 1,441 | 0.2514 | 0.3857 | 0.2425 | 0.3677 |
| Temporal, 2020–2025 | 1,302 | 2,777 | 0.3654 | 0.5652 | 0.3515 | 0.5412 |

M1 reduced primary test MAE by about 3.7%. The paired series bootstrap put
the 95% interval for M1 minus M0 at [−0.0151, −0.0039]. M1 also had lower
errors on the five-season subset and the temporal test set. The temporal
test contained 395 series also seen in training and had higher errors for
both models than the primary test.

## Limitations

IMDb ratings and vote counts come from a current snapshot. Their historical
values at forecast time are unavailable. Airing metadata are recorded by year,
so order within a calendar year cannot be verified from these fields. The
five-season cohort conditions on observed series length, which is known
retrospectively.

The primary report figures use the frozen M1 prediction file. A refit under
the report's pinned environment produced a slightly different test MAE
(0.2593), so the sensitivity comparison on the primary split uses the same
frozen predictions as the team's bootstrap.
