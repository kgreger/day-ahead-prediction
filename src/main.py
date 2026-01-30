import sys

from battery_dispatch import simulate_battery_dispatch
from day_ahead_forecast import forecast_day_ahead_prices


def main():
    # 0) initialize
    model = sys.argv[1] if len(sys.argv) > 1 else "greedy_with_target"
    thresholds = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2

    battery_parameters = {
        "max_charge_power_mw": 10.0,
        "max_discharge_power_mw": 10.0,
        "capacity_mwh": 20.0,
        "charging_efficiency": 0.95,
        "discharging_efficiency": 0.95,
        "initial_soc_percent": 0.5,
        "final_soc_percent": 0.5,
    }

    # 1) generate day-ahead prices for Feb 2
    day_ahead_prices = forecast_day_ahead_prices(target_date="2026-02-02", cache=True)

    # 2) develop optimized dispatch strategy
    #    (models: greedy_with_target / forward_backward_soc_bounding)
    optimized_schedule = simulate_battery_dispatch(
        day_ahead_prices,
        parameters=battery_parameters,
        model=model,
        thresholds=thresholds,
        output=True,
    )
    print(f"\nFinal SoC: {optimized_schedule['soc_mwh'].iloc[-1]:7.2f}")
    print(f"Net profit: {optimized_schedule['net_profit_eur'].iloc[-1]:7.2f}")


if __name__ == "__main__":
    main()
