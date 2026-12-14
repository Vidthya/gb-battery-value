"""A home battery that trades against half-hourly wholesale prices.

Given 48 prices it finds the charge/discharge plan with the highest profit (a linear programme).
Plan with one set of prices (a forecast), then settle with another (what actually happened).

Simplifications, all stated in the README: the battery buys and sells at the wholesale price (a real
home customer pays a retail tariff), there is no battery ageing beyond a fixed cost per kWh
discharged, and the plan starts and ends the day at the same state of charge.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

DT = 0.5   # hours per period


@dataclass(frozen=True)
class Battery:
    capacity_kwh: float = 10.0
    power_kw: float = 5.0
    round_trip_efficiency: float = 0.90
    start_soc: float = 0.5               # fraction of capacity at the start (and minimum at the end)
    degradation_gbp_per_kwh: float = 0.01   # cost per kWh discharged; also stops pointless cycling


def plan(prices_gbp_per_mwh, battery=Battery()):
    """Best (charge_kw, discharge_kw) for each period, for the given prices."""
    p = np.asarray(prices_gbp_per_mwh, dtype=float) / 1000.0     # GBP per kWh
    n = len(p)
    eta = np.sqrt(battery.round_trip_efficiency)
    s0 = battery.start_soc * battery.capacity_kwh

    # Variables: charge[n], discharge[n], state of charge s[n+1]. Minimise cost = buy - sell + wear.
    cost = np.concatenate([p * DT, -p * DT + battery.degradation_gbp_per_kwh * DT, np.zeros(n + 1)])

    a_eq = np.zeros((n + 1, 3 * n + 1))
    b_eq = np.zeros(n + 1)
    a_eq[0, 2 * n] = 1.0
    b_eq[0] = s0
    for t in range(n):
        a_eq[t + 1, 2 * n + t + 1] = 1.0
        a_eq[t + 1, 2 * n + t] = -1.0
        a_eq[t + 1, t] = -eta * DT
        a_eq[t + 1, n + t] = DT / eta

    bounds = ([(0, battery.power_kw)] * n + [(0, battery.power_kw)] * n
              + [(0, battery.capacity_kwh)] * n + [(s0, battery.capacity_kwh)])
    result = linprog(cost, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"Battery plan failed: {result.message}")
    return result.x[:n], result.x[n:2 * n]


def profit(charge_kw, discharge_kw, actual_prices_gbp_per_mwh, battery=Battery()):
    """Money made (GBP) by a plan when it is settled at the actual prices."""
    p = np.asarray(actual_prices_gbp_per_mwh, dtype=float) / 1000.0
    sold = np.asarray(discharge_kw) * DT
    bought = np.asarray(charge_kw) * DT
    return float(np.sum(p * (sold - bought)) - battery.degradation_gbp_per_kwh * np.sum(sold))


def fixed_rule(n=48, battery=Battery(), charge_hours=(1, 5), discharge_hours=(16, 19)):
    """A naive schedule that ignores prices: charge overnight, discharge in the evening (UTC)."""
    eta = np.sqrt(battery.round_trip_efficiency)
    soc = battery.start_soc * battery.capacity_kwh
    charge, discharge = np.zeros(n), np.zeros(n)
    for t in range(n):
        hour = t * DT
        if charge_hours[0] <= hour < charge_hours[1]:
            room = (battery.capacity_kwh - soc) / (eta * DT)
            charge[t] = min(battery.power_kw, room)
            soc += eta * charge[t] * DT
        elif discharge_hours[0] <= hour < discharge_hours[1]:
            available = (soc - battery.start_soc * battery.capacity_kwh) * eta / DT
            discharge[t] = min(battery.power_kw, max(available, 0.0))
            soc -= discharge[t] * DT / eta
    return charge, discharge
