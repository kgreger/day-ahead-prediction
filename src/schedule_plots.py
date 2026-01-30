import os
from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


def plot_soc_and_netprofit(schedule: pd.DataFrame, filename: str) -> None:
    """
    Plot SoC as bars and cumulative net profit as a line on secondary y-axis.
    Exports the figure as PNG to ../output/

    Args:
        schedule (pd.DataFrame): Output of simulate_battery_dispatch function.
        filename (str): Filename of PNG file (automatically prepended by timestamp)
    """

    output_dir = Path("../output")
    schedule_date = schedule["timestamp"].dt.date.min().strftime("%Y-%m-%d")

    # initialize plot
    _, ax1 = plt.subplots(figsize=(16, 6))

    # primary y-axis: SoC as bar chart
    ax1.bar(
        schedule["timestamp"],
        schedule["soc_mwh"],
        width=0.01,
        color="skyblue",
        label="SoC (MWh)",
    )
    ax1.set_ylabel("State of Charge (MWh)")

    # x-axis
    ax1.set_xlabel("Time")
    ax1.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax1.tick_params(axis="x", rotation=45)

    # secondary y-axis: cumulative net profit as line chart
    ax2 = ax1.twinx()
    ax2.plot(
        schedule["timestamp"],
        schedule["net_profit_eur"],
        color="orange",
        linewidth=2,
        label="Cumulative Net Profit (€)",
    )
    ax2.set_ylabel("Cumulative Net Profit (€)")

    # legends
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")

    plt.title(f"Battery SoC and Cumulative Net Profit ({schedule_date})")
    plt.tight_layout()

    # save PNG
    now_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    filename = f"{now_str}-{filename}.png"
    output_path = os.path.join(output_dir, filename)
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved generated plot as '{output_path}'...")
    return
