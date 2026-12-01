"""Shared ratings-only inputs for the M1 and M2 regressors."""

import numpy as np
import pandas as pd


def rating_features(examples: pd.DataFrame) -> pd.DataFrame:
    """Summarize each build_examples history, preserving its row order and index.

    rating_trend is the least-squares slope in rating points per season.
    rating_change is the last observed season's rating minus the previous one's.
    """
    columns = ["last_rating", "mean_rating", "rating_trend", "rating_change",
               "min_rating", "max_rating"]
    rows = []
    for history in examples["history_ratings"]:
        ratings = np.asarray(history, dtype=float)
        if ratings.ndim != 1 or len(ratings) < 2:
            raise ValueError("A rating history must contain at least two seasons")
        mean = ratings.mean()
        seasons = np.arange(len(ratings), dtype=float)
        seasons -= seasons.mean()
        slope = np.dot(seasons, ratings - mean) / np.dot(seasons, seasons)
        rows.append((ratings[-1], mean, slope, ratings[-1] - ratings[-2],
                     ratings.min(), ratings.max()))
    return pd.DataFrame(rows, columns=columns, index=examples.index, dtype=float)
