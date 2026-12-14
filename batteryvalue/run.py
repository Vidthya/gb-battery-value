"""Command line: python -m batteryvalue.run --source elexon --start 2024-01-01 --end 2025-12-31"""
import argparse
import json
from pathlib import Path

from .battery import Battery
from .data import load_prices
from .evaluate import run_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description="Forecast GB prices and value a home battery")
    parser.add_argument("--source", choices=["synthetic", "elexon"], default="synthetic")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--capacity-kwh", type=float, default=10.0)
    parser.add_argument("--power-kw", type=float, default=5.0)
    parser.add_argument("--efficiency", type=float, default=0.90, help="round-trip")
    parser.add_argument("--out", default="results")
    parser.add_argument("--cache-dir", default="data")
    args = parser.parse_args(argv)

    battery = Battery(args.capacity_kwh, args.power_kw, args.efficiency)
    prices = load_prices(args.source, args.start, args.end, args.cache_dir)
    per_day, summary = run_experiment(prices, battery, args.train_fraction)
    summary["source"] = args.source
    summary["battery"] = battery.__dict__

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_day.to_csv(out / "per_day.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Source: {args.source}   test days: {summary['test_days']} ({summary['test_period'][0]} to {summary['test_period'][1]})")
    print("\nForecast error (GBP/MWh)")
    for name, e in summary["forecast_error"].items():
        print(f"  {name:20s} MAE {e['mae_gbp_per_mwh']:7.2f}   RMSE {e['rmse_gbp_per_mwh']:7.2f}")
    print("\nBattery profit per day (GBP) and share of perfect foresight")
    for name, value in summary["battery_gbp_per_day"].items():
        share = summary["share_of_perfect_foresight"][name]
        print(f"  {name:20s} {value:7.3f}   {share:6.1%}")
    print()
    for key, label in (("gbm_minus_last_week_gbp_per_day", "last week"),
                       ("gbm_minus_yesterday_gbp_per_day", "yesterday")):
        gap = summary[key]
        print(f"Gradient boosting minus same-as-{label}: {gap['mean']:+.3f} GBP/day "
              f"(95% CI {gap['ci95'][0]:+.3f} to {gap['ci95'][1]:+.3f})")
    print(f"Saved to {out}/")
    return summary


if __name__ == "__main__":
    main()