"""Getting half-hourly GB wholesale prices.

Real data: Elexon's Market Index Data (MID), a free public API that needs no key.
All timestamps are kept in UTC, on a fixed 30-minute grid, so that every day has exactly
48 periods (UK clock changes would otherwise give days of 46 or 50 settlement periods).
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ELEXON_URL = "https://data.elexon.co.uk/bmrs/api/v1/balancing/pricing/market-index"
PERIODS_PER_DAY = 48
CHUNK_DAYS = 7          # ask for a week at a time to stay well inside any range limit


def parse_mid(payload):
    """Turn one Elexon MID response (a dict with a 'data' list) into a tidy DataFrame."""
    rows = payload.get("data", [])
    if not rows:
        return pd.DataFrame(columns=["time", "provider", "price", "volume"])
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["startTime"], utc=True)
    df = df.rename(columns={"dataProvider": "provider"})
    return df[["time", "provider", "price", "volume"]]


def combine_providers(df):
    """One price per half hour: the volume-weighted average over the providers that traded.

    Where no provider reported any volume the price is left missing (never filled with zero).
    """
    def one(group):
        traded = group[group["volume"] > 0]
        if traded.empty:
            return np.nan
        return float(np.average(traded["price"], weights=traded["volume"]))

    prices = df.groupby("time")[["price", "volume"]].apply(one)
    prices.name = "price"
    return prices


def to_grid(prices, start, end, max_gap=2):
    """Put prices on a complete UTC half-hour grid; fill gaps of up to `max_gap` periods only.

    Days that still have missing prices are dropped, so every kept day has 48 real periods.
    """
    index = pd.date_range(pd.Timestamp(start, tz="UTC"),
                          pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(minutes=30),
                          freq="30min")
    series = prices.reindex(index).interpolate(limit=max_gap, limit_area="inside")
    day = series.index.normalize()
    complete = series.groupby(day).transform(lambda s: s.notna().all())
    return series[complete.astype(bool)]


def fetch_mid(start, end, opener=urllib.request.urlopen, retries=3, pause=1.0):
    """Download MID prices from `start` to `end` (inclusive dates). Returns a price Series."""
    frames = []
    day = pd.Timestamp(start)
    last = pd.Timestamp(end)
    while day <= last:
        chunk_end = min(day + pd.Timedelta(days=CHUNK_DAYS - 1), last)
        query = urllib.parse.urlencode({
            "from": day.strftime("%Y-%m-%dT00:00:00Z"),
            "to": (chunk_end + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"),
            "format": "json",
        })
        payload = _get(f"{ELEXON_URL}?{query}", opener, retries, pause)
        frames.append(parse_mid(payload))
        day = chunk_end + pd.Timedelta(days=1)
    df = pd.concat(frames, ignore_index=True) if frames else parse_mid({})
    return combine_providers(df)


def _get(url, opener, retries, pause):
    for attempt in range(retries):
        try:
            with opener(url, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == retries - 1:
                raise RuntimeError(f"Could not fetch {url}: {error}") from error
            time.sleep(pause * (attempt + 1))


def load_prices(source, start, end, cache_dir="data"):
    """Prices in GBP/MWh on a complete UTC half-hour grid, from the cache if present."""
    if source == "synthetic":
        from .synth import make_prices
        return make_prices(start, end)
    if source != "elexon":
        raise ValueError(f"Unknown source: {source}")
    cache = Path(cache_dir) / f"mid_{start}_{end}.csv"
    if cache.exists():
        raw = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
        raw.index = pd.to_datetime(raw.index, utc=True)
    else:
        raw = fetch_mid(start, end)
        cache.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(cache)
    return to_grid(raw, start, end)
