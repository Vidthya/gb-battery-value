import numpy as np

from batteryvalue.battery import DT, Battery, fixed_rule, plan, profit
from batteryvalue.synth import make_prices


def one_day():
    return make_prices("2024-03-04", "2024-03-04").to_numpy()


def soc_path(charge, discharge, battery):
    eta = np.sqrt(battery.round_trip_efficiency)
    soc = [battery.start_soc * battery.capacity_kwh]
    for c, d in zip(charge, discharge):
        soc.append(soc[-1] + eta * c * DT - d * DT / eta)
    return np.array(soc)


def test_plan_respects_power_capacity_and_ending_charge():
    battery = Battery()
    charge, discharge = plan(one_day(), battery)
    soc = soc_path(charge, discharge, battery)
    assert charge.max() <= battery.power_kw + 1e-6 and discharge.max() <= battery.power_kw + 1e-6
    assert soc.min() >= -1e-6 and soc.max() <= battery.capacity_kwh + 1e-6
    assert soc[-1] >= battery.start_soc * battery.capacity_kwh - 1e-6


def test_flat_prices_earn_nothing():
    charge, discharge = plan(np.full(48, 80.0))
    assert profit(charge, discharge, np.full(48, 80.0)) == 0.0 or abs(profit(charge, discharge, np.full(48, 80.0))) < 1e-9


def test_never_charges_and_discharges_in_the_same_period():
    prices = one_day() - 120          # includes negative prices, where a lazy plan could cheat
    charge, discharge = plan(prices)
    assert np.all(np.minimum(charge, discharge) < 1e-6)


def test_planning_with_the_true_prices_is_at_least_as_good_as_any_other_plan():
    actual = one_day()
    best = profit(*plan(actual), actual)
    wrong = profit(*plan(actual[::-1]), actual)
    rule = profit(*fixed_rule(48), actual)
    assert best >= wrong - 1e-9 and best >= rule - 1e-9


def test_a_less_efficient_battery_never_earns_more():
    actual = one_day()
    good = profit(*plan(actual, Battery(round_trip_efficiency=0.95)), actual, Battery(round_trip_efficiency=0.95))
    poor = profit(*plan(actual, Battery(round_trip_efficiency=0.80)), actual, Battery(round_trip_efficiency=0.80))
    assert good >= poor
