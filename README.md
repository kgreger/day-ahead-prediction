# Battery day-ahead dispatch under uncertain prices (Germany)

This repository contains code for an exemplary implementation of a battery dispatch algorithm based on forecast day-ahead prices. 

The input data is public ([https://www.energy-charts.info/charts/price_spot_market/chart.htm?l=en&c=DE&legendItems=2x1k00](https://www.energy-charts.info/charts/price_spot_market/chart.htm?l=en&c=DE&legendItems=2x1k00)) and updated daily. At the time of development data up to and including Jan 29, 2026 was available. For simplicity reasons it is stored as yearly CSV files  in the `/data` folder for the years 2023-2026.

The forecast should be calculated for Feb 2, 2026 and an optimized battery dispatch schedule to be calculated. The code  can be found in the `/src` folder, results in the `/output` folder.

## How to run
Starting point is the `main.py` file, which can be run immediately. Two possible (positional) command line arguments are:
- model name (see below): can be either `greedy_with_target` (default) or `forward_backward_soc_bounding`, and
- threshold values as floating point number (default: 0.2) to determine the price thresholds for charge & discharge.

Examples:
- `uv run main.py greedy_with_target .2`
- `uv run main.py forward_backward_soc_bounding .3`

`main.py` contains the starting point. This is where all parameters are initialized, as well as the forecast calculation (--> `day_ahead_forecast.py`) and the dispatch schedule modeling (--> `battery_dispatch.py`) triggered.

`day_ahead_forecast.py` contains only one method (`forecast_day_ahead_prices`) that calculates the forecast for a certain `target_date` using all available CSV files in the `/data` folder. An optional parameter `chache` allows for referring to a previously persisted forecast result.

`battery_dispatch.py` also contains only one method `simulate_battery_dispatch`, which invokes methods from `models.py` based on the supplied `data`, `parameters`, `model` name, and `threshold` values. It then saves the generated schedule in `schedule.csv` in the `/output` folder and generates a graphical rendition of the SoC and cumulative net profit (-> `schedule_plots.py`).

The models themselves are implemented in `models.py`.

`schedule_plots.py` contains only one method `plot_soc_and_netprofit` that takes the `schedule` data and saves the generated plot under a provided `filename` (model name by default, automatically prepended by a timestamp).

## Assumptions and development process
### Forecast of day-ahead prices
This forecast can be implemented in a large number of ways, from simple and generalized to incredibly complex. At first, a very simple forecast using exponentional smoothing was considered, but discarded due to the large impact of yearly and daily seasonality in the data. Next, usage of a SARIMA(X) model was considered, which was also discarded due to the large number of factors that would be involved in properly setting it up (let alone confirming that all statistical requirements for using an ARIMA model are fulfilled). In the end, the decision was made to use the rather "black-box" [`Prophet` model by Meta](https://facebook.github.io/prophet/). It accounts for seasonality, weekday effects, and intra-day variations, as can be expected with this kind of data, and can easily handle larger training datasets. Probably not the ideal choice, but a good compromise in complexity, accuracy, as well as development and runtime requirements.

### Optimization of dispatch schedule
The first attempt of an optimized dispatch schedule was to use a simple "greedy" model, which was easy to implement but didn't fulfill the requirement of a target SoC at end-of-day. Hence, an extended model `greedy_with_target` was implemented, which complies with that requirement, at the cost of having to potentially recharge the battery to the desired target SoC at the end of the day, even if prices are not optimal.

Hence, a more complex algorithm `forward_backward_soc_bounding` was derived, which tries to optimize the charge and discharge in such a way that it's always possible to reach the target SoC at the end of the day. This is accomplished by constantly comparing the remaining time steps (and, hence, the maximum possible charging and discharging power) left on that day, and bounding the calculation accordingly.

## Brief method descriptions
### `greedy_with_target`
The algorithm identifies time peroids to charge or discharge based on the top and bottom `threshold` percentiles of the price distribution. Whenever the price is in the lower 20% and the battery has capacity left, it will charge. Conversely, whenever the price is in the top 20% and the battery is not empty, it will discharge:

```
# charge if cheap, discharge if expensive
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
```

In order to fulfil the requirement of a set target SoC at the end of the day, another check needs to happen first, if enough steps are remaining to charge or discharge from the current SoC to the target SoC:

```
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
```

![Model result: greedy_with_target](/output/2026-01-30-16-19-52-greedy_with_target.png)

The total net profit for this model was **762.70 €**.

### `forward_backward_soc_bounding`
In attempt to make the result better by making the algorithm more complex, it was attempted to introduce a more intelligent approach to ensure the target SoC is reached at the end of the day. For that, another check was implemented to decide if the battery should be charged or discharged whilst still being able to meet the requirement:

```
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
```

The **forward constraint** is: the battery maximum can't be exceeded.
The **backward constraint** is: enough energy must be left so that the target SoC can be reached given the maximum discharge.

The remainder of the model is widely identical to the `greedy_with_target` approach. 

As it turns out, though, this model leads to more charge and discharge events, which in the end lead to a lower expected net profit given the same input data and assumptions.

![Model result: greedy_with_target](/output/2026-01-30-16-20-17-forward_backward_soc_bounding.png)

The total net profit for this model was **151.24 €**.

**Hence, the `greedy_with_target` model should be given preference over the `forward_backward_soc_bounding` model.**

## Optimization possibilities
Easiest optimization possibilities are the more careful implementation of more advanced forecasting and dispatch scheduling algorithms, including statistical tests regarding the properties of the training data distribution etc. Using proper algorithms such as SARIMA(X), GAMs, or deep learning for day-ahead price forecasting (incl. additional external factors such as network load, weather data, etc.) or more advanced optimization using linear programming will also undoubtely improve model output and usefulness.

Another optimization without changing models would be to dial in the charge/discharge thresholds using an optimization function - possibly even using asymmetrical thresholds for charge and discharge price regions.

Speaking of training data, both the volume of data could be extended by including more years of historical data, as well as the method of obtaining the data could be switched to an API instead of using manually downloaded CSV files.