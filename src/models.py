import numpy as np
import pandas as pd


def greedy_with_target(
    data: pd.DataFrame, parameters: dict, thresholds: float, output: bool = False
) -> pd.DataFrame:
    """
    Simulate a greedy battery dispatch strategy with a set target SoC
    for a given DataFrame of day-ahead prices.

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
            - 'initial_soc_percent': Initial SoC (% of capacity)
            - 'final_soc_percent': Final SoC target (% of capacity)
        thresholds (float): Charging/discharging thresholds.
        output (bool): Whether or not data should be displayed.

    Returns:
        pd.DataFrame: Original DataFrame with additional columns:
            - 'p_charge_mw'
            - 'p_discharge_mw'
            - 'soc_mwh'
            - 'cumulative_cost_eur'
            - 'cumulative_revenue_eur'
            - 'net_profit_eur'
    """

    prices = data["price_forecast_eur_per_mwh"].values
    steps = len(prices)

    soc = parameters["capacity_mwh"] * parameters["initial_soc_percent"]
    final_soc = parameters["capacity_mwh"] * parameters["final_soc_percent"]

    # 20% thresholds for heuristic: charge, discharge, else idle
    charge_threshold = np.percentile(prices, thresholds * 100)
    discharge_threshold = np.percentile(prices, 100 - (thresholds * 100))

    # initialize result arrays/variables
    charge = np.zeros(steps)
    discharge = np.zeros(steps)
    soc_trace = np.zeros(steps)
    cumulative_cost = np.zeros(steps)
    cumulative_revenue = np.zeros(steps)
    net_cumulative = np.zeros(steps)
    total_cost = total_revenue = 0.0

    for t, price in enumerate(prices):
        remaining = steps - t - 1
        remaining_charge_energy = (
            remaining
            * parameters["max_charge_power_mw"]
            * parameters["charging_efficiency"]
            * 0.25
        )

        # determine minimum SoC to meet final target
        soc_min = max(0.0, final_soc - remaining_charge_energy)
        c = d = 0.0

        # force final SoC if last step
        if t == steps - 1:
            if soc < final_soc:
                # charge exactly what’s needed
                c = min(
                    parameters["max_charge_power_mw"],
                    (final_soc - soc) / (parameters["charging_efficiency"] * 0.25),
                )
                soc += (c * 0.25) * parameters["charging_efficiency"]
            elif soc > final_soc:
                # discharge exactly what’s needed
                d = min(
                    parameters["max_discharge_power_mw"],
                    (soc - final_soc) * parameters["discharging_efficiency"] / 0.25,
                )
                soc -= (d * 0.25) / parameters["discharging_efficiency"]
        else:
            # forced charging to meet final SoC
            if (
                soc + remaining_charge_energy < final_soc
                and soc < parameters["capacity_mwh"]
            ):
                c = min(
                    parameters["max_charge_power_mw"],
                    (parameters["capacity_mwh"] - soc)
                    / (parameters["charging_efficiency"] * 0.25),
                )
                soc += (c * 0.25) * parameters["charging_efficiency"]
            # charge if cheap, discharge if expensive
            elif price <= charge_threshold and soc < parameters["capacity_mwh"]:
                c = min(
                    parameters["max_charge_power_mw"],
                    (parameters["capacity_mwh"] - soc)
                    / (parameters["charging_efficiency"] * 0.25),
                )
                soc += (c * 0.25) * parameters["charging_efficiency"]
            elif price >= discharge_threshold and soc > soc_min:
                d = min(
                    parameters["max_discharge_power_mw"],
                    (soc - soc_min) * parameters["discharging_efficiency"] / 0.25,
                )
                soc -= (d * 0.25) / parameters["discharging_efficiency"]

        charge[t] = c * 0.25
        discharge[t] = d * 0.25
        soc_trace[t] = soc

        # costs and revenues
        step_cost = c * price * 0.25
        step_revenue = d * price * 0.25
        total_cost += step_cost
        total_revenue += step_revenue
        cumulative_cost[t] = total_cost
        cumulative_revenue[t] = total_revenue
        net_cumulative[t] = total_revenue - total_cost

        if output:
            print(
                f"t={t:03d} | price={price:7.2f} | charge={charge[t]:6.2f} | discharge={discharge[t]:6.2f} | SoC={soc_trace[t]:7.2f}"
            )

    # prepare result DataFrame
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["p_charge_mw"] = charge
    data["p_discharge_mw"] = discharge
    data["soc_mwh"] = soc_trace
    data["cumulative_cost_eur"] = cumulative_cost
    data["cumulative_revenue_eur"] = cumulative_revenue
    data["net_profit_eur"] = net_cumulative

    return data


def forward_backward_soc_bounding(
    data: pd.DataFrame, parameters: dict, thresholds: float, output: bool = False
) -> pd.DataFrame:
    """
    Simulate a battery dispatch strategy using a slightly more advanced
    forward-backward SoC bounding for a given DataFrame of day-ahead prices.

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
            - 'initial_soc_percent': Initial SoC (% of capacity)
            - 'final_soc_percent': Final SoC target (% of capacity)
        thresholds (float): Charging/discharging thresholds.
        output (bool): Whether or not data should be displayed.

    Returns:
        pd.DataFrame: Original DataFrame with additional columns:
            - 'p_charge_mw'
            - 'p_discharge_mw'
            - 'soc_mwh'
            - 'cumulative_cost_eur'
            - 'cumulative_revenue_eur'
            - 'net_profit_eur'
    """

    prices = data["price_forecast_eur_per_mwh"].values
    steps = len(prices)

    soc = parameters["capacity_mwh"] * parameters["initial_soc_percent"]
    final_soc = parameters["capacity_mwh"] * parameters["final_soc_percent"]

    # 20% thresholds for heuristic: charge, discharge, else idle
    charge_threshold = np.percentile(prices, thresholds * 100)
    discharge_threshold = np.percentile(prices, 100 - (thresholds * 100))

    # initialize result arrays/variables
    charge = np.zeros(steps)
    discharge = np.zeros(steps)
    soc_trace = np.zeros(steps)
    cumulative_cost = np.zeros(steps)
    cumulative_revenue = np.zeros(steps)
    net_cumulative = np.zeros(steps)
    total_cost = total_revenue = 0.0

    for t, price in enumerate(prices):
        remaining = steps - t - 1

        # forward-backward SoC bounding (how much can we still charge/discharge today?)
        remaining_charge_energy = (
            remaining
            * (parameters["max_charge_power_mw"] * 0.25)
            * parameters["charging_efficiency"]
        )
        remaining_discharge_energy = (
            remaining
            * (parameters["max_discharge_power_mw"] * 0.25)
            * parameters["discharging_efficiency"]
        )

        soc_min = max(0.0, final_soc - remaining_charge_energy)
        soc_max = min(
            parameters["capacity_mwh"], final_soc + remaining_discharge_energy
        )

        c = d = 0.0

        # charge, discharge if required for final SoC
        if soc <= soc_min:
            c = min(
                parameters["max_charge_power_mw"],
                (soc_max - soc) / (parameters["charging_efficiency"] * 0.25),
            )
            soc += (c * 0.25) * parameters["charging_efficiency"]
        elif soc >= soc_max:
            d = min(
                parameters["max_discharge_power_mw"],
                (soc - soc_min) * (parameters["discharging_efficiency"] / 0.25),
            )
            soc -= (d * 0.25) / parameters["discharging_efficiency"]
        # charge if cheap, discharge if expensive
        elif price <= charge_threshold:
            c = min(
                parameters["max_charge_power_mw"],
                (soc_max - soc) / (parameters["charging_efficiency"] * 0.25),
            )
            soc += (c * 0.25) * parameters["charging_efficiency"]
        elif price >= discharge_threshold:
            d = min(
                parameters["max_discharge_power_mw"],
                (soc - soc_min) * (parameters["discharging_efficiency"] / 0.25),
            )
            soc -= (d * 0.25) / parameters["discharging_efficiency"]

        charge[t] = c * 0.25
        discharge[t] = d * 0.25
        soc_trace[t] = soc

        # costs and revenues
        step_cost = c * price * 0.25
        step_revenue = d * price * 0.25
        total_cost += step_cost
        total_revenue += step_revenue
        cumulative_cost[t] = total_cost
        cumulative_revenue[t] = total_revenue
        net_cumulative[t] = total_revenue - total_cost

        if output:
            print(
                f"t={t:03d} | price={price:7.2f} | charge={charge[t]:6.2f} | discharge={discharge[t]:6.2f} | SoC={soc_trace[t]:7.2f}"
            )

    # prepare result DataFrame
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["p_charge_mw"] = charge
    data["p_discharge_mw"] = discharge
    data["soc_mwh"] = soc_trace
    data["cumulative_cost_eur"] = cumulative_cost
    data["cumulative_revenue_eur"] = cumulative_revenue
    data["net_profit_eur"] = net_cumulative

    return data
