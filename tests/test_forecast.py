import json

import numpy as np

from batteryvalue.evaluate import run_experiment
from batteryvalue.features import FEATURES, make_features, usable_days
from batteryvalue.run import main
from batteryvalue.synth import make_prices


def test_features_for_a_day_do_not_depend_on_that_day_or_later():
    prices = make_prices("2024-01-01", "2024-02-29")
    base = make_features(prices)
    day = base["day"].unique()[20]
    changed = prices.copy()
    changed[changed.index.normalize() >= day] += 500       # rewrite the future, including the day itself
    after = make_features(changed)
    mask = base["day"] == day
    assert np.allclose(base.loc[mask, FEATURES].to_numpy(dtype=float),
                       after.loc[mask, FEATURES].to_numpy(dtype=float), equal_nan=True)


def test_usable_days_need_the_target_and_both_lags():
    prices = make_prices("2024-01-01", "2024-02-15")
    assert len(usable_days(make_features(prices))) == 39      # 46 days minus the 7 with no week of history


def test_experiment_summary_is_consistent():
    prices = make_prices("2024-01-01", "2024-05-31")
    per_day, summary = run_experiment(prices)
    assert summary["train_days"] + summary["test_days"] == len(usable_days(make_features(prices)))
    assert (per_day["perfect_foresight"] >= per_day.drop(columns="perfect_foresight").max(axis=1) - 1e-9).all()
    assert summary["share_of_perfect_foresight"]["perfect_foresight"] == 1.0
    assert summary["test_period"][0] > "2024-03"               # tested on later days than it trained on


def test_command_line_writes_results(tmp_path):
    main(["--source", "synthetic", "--start", "2024-01-01", "--end", "2024-04-30", "--out", str(tmp_path)])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["source"] == "synthetic" and (tmp_path / "per_day.csv").exists()
