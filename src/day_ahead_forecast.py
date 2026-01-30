from pathlib import Path

import pandas as pd
from prophet import Prophet


def forecast_day_ahead_prices(target_date: str, cache: bool = False) -> pd.DataFrame:
    """
    Predict a day-ahead price forecast for Germany spot prices for a given date,
    based on available data located as CSV files in the /data folder.

    Args:
        target_date (str): Target date to forecast the prices for.
        cache (bool): Should a cached forecast be used if available?

    Returns:
        pd.DataFrame: DataFrame with day-ahead price forecasts in 15-minute intervals:
            - 'timestamp'
            - 'price_forecast_eur_per_mwh'
    """

    data_dir = Path("../data")
    output_dir = Path("../output")
    output_file_path = Path(output_dir, "forecast.csv")

    # can/should we load cached data?
    if cache and output_file_path.exists():
        print("Using cached forecast...")
        return pd.read_csv(output_file_path)

    # read and combine all CSV files
    print("Calculating fresh forecast...")
    df = pd.concat(
        (pd.read_csv(csv_file) for csv_file in sorted(data_dir.glob("*.csv"))),
        ignore_index=True,
    )

    # fix DST issues by converting to UTC
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["timestamp"] = df["timestamp"].dt.tz_localize(None)

    # create dataframe for Prophet
    prophet_df = (
        pd.DataFrame({"ds": df["timestamp"], "y": df["price"]})
        .sort_values("ds")
        .reset_index(drop=True)
    )

    # fit model
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=True,
        interval_width=0.95,
    )
    model.fit(prophet_df)

    # predict next days' prices until target date (+1 to account for possible DST overlaps)
    last_observed_day = prophet_df["ds"].max().normalize()
    target_day = pd.to_datetime(target_date).normalize()
    days_needed = (target_day - last_observed_day).days + 1
    future = model.make_future_dataframe(periods=96 * (days_needed + 1), freq="15min")
    forecast = model.predict(future)

    # convert timestamp back to local time (incl. DST)
    forecast["ds_local"] = (
        forecast["ds"].dt.tz_localize("UTC").dt.tz_convert("Europe/Berlin")
    )

    # return prices for target day
    target_day_forecast = forecast[
        forecast["ds"].dt.normalize() == target_day
    ].sort_values("ds")

    target_day_forecast.rename(
        columns={"ds": "timestamp", "yhat": "price_forecast_eur_per_mwh"}, inplace=True
    )

    # save forecast so it can be reused
    print("Saving calculated forecast...")
    target_day_forecast[["timestamp", "price_forecast_eur_per_mwh"]].to_csv(
        output_file_path, index=False
    )

    return target_day_forecast[["timestamp", "price_forecast_eur_per_mwh"]]
