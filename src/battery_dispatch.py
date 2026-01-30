from pathlib import Path

import pandas as pd

from models import forward_backward_soc_bounding, greedy_with_target
from schedule_plots import plot_soc_and_netprofit


def simulate_battery_dispatch(
    data: pd.DataFrame,
    parameters: dict,
    model: str = "greedy_with_target",
    thresholds: float = 0.2,
    output: bool = False,
) -> pd.DataFrame:
    """
    Simulate a battery dispatch strategy for a given DataFrame
    of day-ahead prices and plot results into a PNG file.

    Args:
        data (pd.DataFrame): Must contain columns:
            - 'timestamp'
            - 'price_forecast_eur_per_mwh'
        parameters (dict): Dictionary containing battery parameters:
            - 'capacity_mwh': Maximum energy capacity (MWh)
            - 'max_charge_power_mw': Maximum charging power (MW)
            - 'max_discharge_power_mw': Maximum discharging power (MW)
            - 'charging_efficiency': Charging efficiency (%)
            - 'discharging_efficiency': Discharging efficiency (%)
            - 'initial_soc_percent': Initial SOC (% of capacity)
            - 'final_soc_percent': Final SOC target (% of capacity)
        thresholds (float): Charging/discharging thresholds.
        output (bool): Whether or not data should be displayed.

    Returns:
        pd.DataFrame: Original DataFrame with additional columns:
            - 'charge'
            - 'discharge'
            - 'soc'
            - 'cumulative_cost'
            - 'cumulative_revenue'
            - 'net_profit'
    """

    # run model
    print(f"\nModel: {model}")
    match model:
        case "forward_backward_soc_bounding":
            schedule = forward_backward_soc_bounding(
                data, parameters, thresholds, output
            )
        case _:
            schedule = greedy_with_target(data, parameters, thresholds, output)

    # create plot
    plot_soc_and_netprofit(schedule, model)

    # save and return schedule
    print("Saving calculated schedule...")
    output_dir = Path("../output")
    output_file_path = Path(output_dir, "schedule.csv")
    schedule[["timestamp", "p_charge_mw", "p_discharge_mw", "soc_mwh"]].to_csv(
        output_file_path, index=False
    )
    return schedule
