# GB battery value: forecasting wholesale prices and valuing flexibility

(https://github.com/Vidthya/gb-battery-value/actions/workflows/tests.yml/badge.svg)

A small, tested pipeline that answers one question:

If you can only forecast tomorrow's half-hourly GB electricity prices imperfectly, how much of a home battery's value do you actually capture?

1. Data. Half-hourly GB wholesale prices from Elexon's Market Index Data (a free public API, no key needed).
2. Forecast. Day-ahead prices from two simple baselines (same as yesterday, same as last week) and a gradient-boosted model, judged on days after the training period.
3. Value. A 10 kWh / 5 kW battery plans its day with a linear programme using each forecast, then is paid at the prices that actually happened. Compared with perfect foresight (the upper limit) and with a fixed overnight-charge, evening-discharge rule.

## Run it
```
pip install -r requirements.txt
python -m batteryvalue.run --source elexon --start 2024-01-01 --end 2025-12-31
```

Without internet, --source synthetic runs on made-up prices. 

In Docker:
```
docker build -t gb-battery-value .
docker run --rm gb-battery-value --source elexon --start 2024-01-01 --end 2025-12-31
```

Tests: pip install -r requirements-dev.txt then pytest.

## Results 

Trained on 2024-01-01 to 2025-05-24, tested on 216 complete days from 2025-05-25 to 2025-12-31. Battery: 10 kWh, 5 kW, 90% round-trip efficiency, wholesale prices, 1p/kWh wear cost.

Strategy	Forecast MAE (GBP/MWh)	Profit per day (GBP)	Share of perfect foresight
Perfect foresight (upper limit)	n/a	0.443	100%
Gradient boosting	14.91	0.252	56.8%
Same as yesterday	20.46	0.175	39.4%
Same as last week	25.75	0.170	38.3%
Fixed overnight/evening rule	n/a	0.046	10.4%

Gradient boosting minus same-as-yesterday: +0.077 GBP/day (95% CI +0.057 to +0.098). Gradient boosting minus same-as-last-week: +0.082 GBP/day (95% CI +0.059 to +0.106).

What this means: a better forecast captures noticeably more of the battery's available value. The absolute amounts are small (about GBP 92 a year for the model, if the test period were typical, against GBP 162 with perfect foresight) because this is wholesale arbitrage for one home battery with the simplifications in the Assumptions table and Limits section. It is not what a household would earn on a retail tariff, and it is not the value of balancing or ancillary services.

## How it works

For each day, the forecast uses only data up to the previous midnight. The battery plans its 48 half-hours from the forecast, then it is paid at the real prices. Every strategy is scored on the same held-out days, so none gets an easier set.

## Project layout
```
batteryvalue/
  data.py       download and clean Elexon prices
  synth.py      made-up prices for tests and offline runs
  features.py   inputs for the day-ahead forecast (no look-ahead)
  models.py     two baselines and the gradient-boosted model
  battery.py    battery planner (linear programme) and a fixed-rule baseline
  evaluate.py   forecast error and battery value on held-out days
  run.py        command line
tests/          12 tests: battery limits, no look-ahead, data cleaning, end to end
results_real/   summary of the real-data run reported above
```

## Data and attribution

Prices: Elexon Insights Solution, Market Index Data (APX and N2EX providers), used under Elexon's BMRS data licence terms. The data is downloaded on the first run and cached in data/, not stored in the repo itself.

## Assumptions

| Assumption | Value used | Why it matters |
|---|---|---|
| Battery size | 10 kWh | Sets the most energy that can be shifted in a day |
| Maximum power | 5 kW | Limits how fast it can charge or discharge |
| Round-trip efficiency | 90% | Every cycle loses 10% of the energy, which shrinks small price gaps |
| Wear cost | 1p per kWh discharged | A fixed stand-in for ageing. Stops pointless cycling |
| Start and end charge | 50% | The day must end at least as full as it started, so it cannot drain stored energy |
| Buy and sell price | Wholesale (Market Index) | A household pays a retail tariff, so profits here are not household profits |
| Revenue streams | Price arbitrage only | No balancing, capacity or flexibility service payments |
| Day definition | UTC, 48 half-hours | Avoids 46- and 50-period days at clock changes, but shifts local peaks by an hour in summer |
| Missing prices | Gaps of 2 periods or fewer filled; other days dropped | Keeps every day complete without inventing long stretches |
| Train / test split | First 70% of days train, last 30% test | One split only. No rolling re-fit |

## Design choices that matter

- No look-ahead. The forecast for day D uses prices from day D-1 and earlier only. A test rewrites the prices of day D and later, and checks that the features for day D do not change.
- Time-based split. Train on the first 70% of days, test on the last 30%. Never a random split.
- Fair comparison. The model is compared with simple baselines, using a paired confidence interval on the daily difference, not only average error.
- Untraded periods stay missing. Where no provider reported any volume, the price is left empty, never set to zero.

## Limits 
- The battery buys and sells at the wholesale price. A real household pays a retail tariff, so these profits are not what a household would see.
- Wholesale index prices are not what a flexibility aggregator is paid in balancing or ancillary markets.
- One battery, one day at a time, starting and ending the day at 50% charge.
- The test period is late May to December 2025, so it does not cover a full year or every season.
- A single train/test split, not a rolling re-fit.
- The forecast sees only past prices. It has no weather, demand or generation forecasts.

## Reproducibility

Random seeds are fixed, so results should match to within a small rounding difference.

## Testing and CI

Run pytest. CI runs the tests on Python 3.10 and 3.12, and builds the Docker image.

## What I would do next
- Add weather and demand forecasts as inputs, since wind and demand drive GB prices.
- Re-fit on a rolling basis instead of one train/test split, and report results by season.
