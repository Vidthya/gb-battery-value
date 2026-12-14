"""Features for a day-ahead price forecast.

The forecast for day D is made at midnight at the start of D, so it may use prices from day D-1
and earlier but nothing from D itself. Every feature below is built from data before day D.
"""
import numpy as np
import pandas as pd

from .data import PERIODS_PER_DAY

FEATURES = ["lag_1d", "lag_7d", "prev_mean", "prev_min", "prev_max", "prev_std",
            "week_mean", "last_price", "sp", "dow", "month"]


def daily_matrix(prices):
    """Prices as an array of shape (days, 48) over every calendar day, NaN where a day is missing."""
    days = pd.date_range(prices.index.min().normalize(), prices.index.max().normalize(), freq="D")
    full = pd.date_range(days[0], days[-1] + pd.Timedelta(days=1), freq="30min", inclusive="left")
    return days, prices.reindex(full).to_numpy().reshape(len(days), PERIODS_PER_DAY)


def make_features(prices):
    """One row per (day, half hour), with the target price and the information known at midnight."""
    days, matrix = daily_matrix(prices)
    rows = []
    for i in range(7, len(days)):
        prev = matrix[i - 1]
        week = matrix[i - 7:i]
        frame = pd.DataFrame({
            "day": days[i],
            "sp": np.arange(PERIODS_PER_DAY),
            "lag_1d": prev,
            "lag_7d": matrix[i - 7],
            "prev_mean": np.nanmean(prev) if not np.isnan(prev).all() else np.nan,
            "prev_min": np.nanmin(prev) if not np.isnan(prev).all() else np.nan,
            "prev_max": np.nanmax(prev) if not np.isnan(prev).all() else np.nan,
            "prev_std": np.nanstd(prev) if not np.isnan(prev).all() else np.nan,
            "week_mean": np.nanmean(week) if not np.isnan(week).all() else np.nan,
            "last_price": prev[-1],
            "dow": days[i].dayofweek,
            "month": days[i].month,
            "target": matrix[i],
        })
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def usable_days(features):
    """Days where the target, yesterday and last week's same day are all complete.

    Every strategy is compared on exactly these days, so none gets an easier set than another.
    """
    ok = features.groupby("day").apply(
        lambda g: bool(g["target"].notna().all() and g["lag_1d"].notna().all() and g["lag_7d"].notna().all()),
        include_groups=False)
    return list(ok[ok].index)
