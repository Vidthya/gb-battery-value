# GB battery value: forecasting wholesale prices and valuing flexibility

![tests](https://github.com/Vidthya/gb-battery-value/actions/workflows/tests.yml/badge.svg)

A small, tested, containerised pipeline that answers one question:

> **If you can only forecast tomorrow's half-hourly GB electricity prices imperfectly, how much of a
> home battery's value do you actually capture?**

1. **Data.** Half-hourly GB wholesale prices from Elexon's Market Index Data (free public API, no key).
2. **Forecast.** Day-ahead prices from two baselines (same as yesterday, same as last week) and a
   gradient-boosted model, judged on days after the training period.
3. **Value.** A 10 kWh / 5 kW battery plans its day with a linear programme using each forecast, and is
   then paid at the prices that actually happened. Compared with perfect foresight (the upper limit)
   and with a fixed overnight-charge / evening-discharge rule.

## Run it

```
pip install -r requirements.txt
python -m batteryvalue.run --source elexon --start 2024-01-01 --end 2025-12-31
```

Without internet, `--source synthetic` runs on made-up prices (**not real; says nothing about the market**).

In Docker:

```
docker build -t gb-battery-value .
docker run --rm gb-battery-value --source elexon --start 2024-01-01 --end 2025-12-31
```

Tests: `pip install -r requirements-dev.txt && pytest`

## Design choices that matter

- **No look-ahead.** The forecast for day D uses prices from D-1 and earlier only. A test rewrites the prices of
  day D and later, and checks the features for day D do not change.
- **Time-based split.** Train on the first 70% of days, test on the last 30%. Never a random split.
- **Same days for every strategy.** Each strategy is scored on the same test days, so none gets an easier set.
- **Honest comparison.** The model is compared with simple baselines, with a paired confidence interval on the
  daily difference, not only on average error.
- **Fixed 48-period days.** Everything is in UTC on a 30-minute grid, so clock changes cannot create days
  with 46 or 50 periods. Gaps of up to two periods are filled; days with larger gaps are dropped.
- **Untraded periods stay missing.** Where no provider reported any volume, the price is left empty, never set to zero.

## Results

*Add your real-data run here, with the date range, the test period and the table printed by the command.
Do not paste synthetic results as if they were market results.*

## Limits (read before quoting any number)

- The battery buys and sells at the **wholesale** price. A real home customer pays a retail tariff, so
  profits here are not what a household would see.
- Battery ageing is a fixed 1p per kWh discharged. No degradation model, no warranty limits.
- Wholesale index prices are not the same as the prices a flexibility aggregator is paid in balancing
  or ancillary markets. This models price arbitrage only.
- One battery, one day at a time, starting and ending at 50% charge.
- A single train/test split, not a rolling re-fit, over one period of market history.
- Annualised figures (`x 365`) assume the test period is typical, which it may not be.
