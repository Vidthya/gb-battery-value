"""Forecast accuracy and battery value, on days the models have never seen."""
import numpy as np
import pandas as pd

from .battery import Battery, fixed_rule, plan, profit
from .features import make_features, usable_days
from .models import GradientBoostedForecaster, predict_same_as_last_week, predict_same_as_yesterday

STRATEGIES = ["perfect_foresight", "gradient_boosting", "same_as_last_week", "same_as_yesterday", "fixed_rule"]


def run_experiment(prices, battery=Battery(), train_fraction=0.7, seed=0):
    features = make_features(prices)
    days = usable_days(features)
    if len(days) < 30:
        raise ValueError(f"Only {len(days)} complete days; need at least 30.")
    cut = int(len(days) * train_fraction)
    train_days, test_days = days[:cut], days[cut:]
    train = features[features["day"].isin(train_days)]
    test = features[features["day"].isin(test_days)].copy()

    model = GradientBoostedForecaster(seed).fit(train)
    test["gradient_boosting"] = model.predict(test)
    test["same_as_yesterday"] = predict_same_as_yesterday(test)
    test["same_as_last_week"] = predict_same_as_last_week(test)

    rows = []
    for day, group in test.groupby("day"):
        actual = group["target"].to_numpy()
        record = {"day": day}
        record["perfect_foresight"] = profit(*plan(actual, battery), actual, battery)
        for name in ("gradient_boosting", "same_as_last_week", "same_as_yesterday"):
            record[name] = profit(*plan(group[name].to_numpy(), battery), actual, battery)
        record["fixed_rule"] = profit(*fixed_rule(len(actual), battery), actual, battery)
        rows.append(record)
    per_day = pd.DataFrame(rows).set_index("day")

    errors = {}
    for name in ("gradient_boosting", "same_as_last_week", "same_as_yesterday"):
        diff = test[name] - test["target"]
        errors[name] = {"mae_gbp_per_mwh": float(diff.abs().mean()),
                        "rmse_gbp_per_mwh": float(np.sqrt((diff ** 2).mean()))}

    mean = per_day.mean()
    def paired(a, b):
        gap = per_day[a] - per_day[b]
        se = gap.std(ddof=1) / np.sqrt(len(gap))
        return {"mean": float(gap.mean()),
                "ci95": [float(gap.mean() - 1.96 * se), float(gap.mean() + 1.96 * se)]}

    summary = {
        "train_days": len(train_days), "test_days": len(test_days),
        "test_period": [str(test_days[0].date()), str(test_days[-1].date())],
        "forecast_error": errors,
        "battery_gbp_per_day": {k: float(mean[k]) for k in STRATEGIES},
        "battery_gbp_per_year_if_typical": {k: float(mean[k] * 365) for k in STRATEGIES},
        "share_of_perfect_foresight": {k: float(mean[k] / mean["perfect_foresight"]) for k in STRATEGIES},
        "gbm_minus_last_week_gbp_per_day": paired("gradient_boosting", "same_as_last_week"),
        "gbm_minus_yesterday_gbp_per_day": paired("gradient_boosting", "same_as_yesterday"),
    }
    return per_day, summary
