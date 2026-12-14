"""Made-up half-hourly prices with a realistic shape, for tests and for running offline.

These are NOT real prices. Results from this source say nothing about the real market.
"""
import numpy as np
import pandas as pd


def make_prices(start, end, seed=11):
    index = pd.date_range(pd.Timestamp(start, tz="UTC"),
                          pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(minutes=30),
                          freq="30min")
    rng = np.random.default_rng(seed)
    hour = index.hour + index.minute / 60
    # Morning and evening peaks, a midday dip (solar), cheaper nights and weekends.
    shape = (18 * np.exp(-((hour - 8) / 2.0) ** 2)
             + 35 * np.exp(-((hour - 18) / 2.2) ** 2)
             - 14 * np.exp(-((hour - 13) / 2.5) ** 2)
             - 10 * np.exp(-((hour - 3) / 3.0) ** 2))
    weekend = np.where(index.dayofweek >= 5, -9.0, 0.0)
    season = 12 * np.cos(2 * np.pi * (index.dayofyear - 15) / 365.25)
    # A slowly changing "wind and gas" level shared by whole days, plus half-hour noise.
    days = index.normalize()
    day_level = pd.Series(rng.normal(0, 14, len(np.unique(days))), index=np.unique(days)).reindex(days).to_numpy()
    noise = np.zeros(len(index))
    for i in range(1, len(index)):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 4)
    price = 75 + shape + weekend + season + day_level + noise
    spikes = rng.random(len(index)) < 0.004
    price = price + spikes * rng.uniform(60, 250, len(index))
    return pd.Series(price, index=index, name="price")
