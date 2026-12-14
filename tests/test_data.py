import io
import json
import urllib.error

import numpy as np
import pandas as pd

from batteryvalue import data
from batteryvalue.synth import make_prices


def payload():
    return {"data": [
        {"startTime": "2024-03-04T00:00:00Z", "dataProvider": "APXMIDP", "settlementDate": "2024-03-04",
         "settlementPeriod": 1, "price": 50.0, "volume": 100.0},
        {"startTime": "2024-03-04T00:00:00Z", "dataProvider": "N2EXMIDP", "settlementDate": "2024-03-04",
         "settlementPeriod": 1, "price": 0.0, "volume": 0.0},
        {"startTime": "2024-03-04T00:30:00Z", "dataProvider": "APXMIDP", "settlementDate": "2024-03-04",
         "settlementPeriod": 2, "price": 40.0, "volume": 100.0},
        {"startTime": "2024-03-04T00:30:00Z", "dataProvider": "N2EXMIDP", "settlementDate": "2024-03-04",
         "settlementPeriod": 2, "price": 70.0, "volume": 300.0},
        {"startTime": "2024-03-04T01:00:00Z", "dataProvider": "APXMIDP", "settlementDate": "2024-03-04",
         "settlementPeriod": 3, "price": 0.0, "volume": 0.0},
    ]}


def test_providers_are_volume_weighted_and_untraded_periods_stay_missing():
    prices = data.combine_providers(data.parse_mid(payload()))
    assert prices.iloc[0] == 50.0                       # the provider with no volume is ignored
    assert abs(prices.iloc[1] - (40 * 100 + 70 * 300) / 400) < 1e-9
    assert np.isnan(prices.iloc[2])                     # nobody traded: missing, not zero


def test_days_with_long_gaps_are_dropped_and_short_gaps_filled():
    prices = make_prices("2024-03-04", "2024-03-06")
    prices.iloc[10:12] = np.nan                          # short gap on day 1: filled
    prices.iloc[60:70] = np.nan                          # long gap on day 2: day dropped
    grid = data.to_grid(prices, "2024-03-04", "2024-03-06")
    kept_days = set(grid.index.normalize())
    assert pd.Timestamp("2024-03-04", tz="UTC") in kept_days
    assert pd.Timestamp("2024-03-05", tz="UTC") not in kept_days
    assert grid.notna().all()


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_fetch_asks_for_a_week_at_a_time_and_retries(monkeypatch):
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    calls = []

    def opener(url, timeout=0):
        calls.append(url)
        if len(calls) == 1:
            raise urllib.error.URLError("temporary")
        return FakeResponse(json.dumps(payload()).encode())

    prices = data.fetch_mid("2024-03-04", "2024-03-20", opener=opener)   # 17 days = 3 chunks
    assert len(calls) == 4            # one failed attempt, then three chunks
    assert "format=json" in calls[1] and len(prices) >= 2
