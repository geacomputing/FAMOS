#!/usr/bin/env python3
# Marco Miani
# Special Research Scientist | Physical Oceanography
# Oceanography Center
# University of Cyprus
"""Create visual quality-control plots from the validated hourly deliverable."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Work on a server with no graphical display.
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    config = json.loads((ROOT / "config.json").read_text())
    output = ROOT / config["paths"]["output"]
    metadata = json.loads((output / "metadata.txt").read_text())
    df = pd.read_csv(output / "metocean_hourly.csv", parse_dates=["time_utc"])
    time = df["time_utc"]
    if (
        time.duplicated().any()
        or not (time.diff().dropna() == pd.Timedelta(hours=1)).all()
    ):
        raise ValueError("Plots require unique, consecutive hourly timestamps")

    # The gray region marks the original, unexpanded request. Offsets remain
    # visible outside it, making the local-day and UTC boundary choice apparent.
    start, stop = (pd.Timestamp(t) for t in metadata["requested_window_utc_half_open"])
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 140,
            "savefig.dpi": 160,
        }
    )

    def panel(title, count):
        fig, axes = plt.subplots(
            count, 1, figsize=(12, 2.25 * count), sharex=True, constrained_layout=True
        )
        fig.suptitle(
            f"{metadata['location']['name']} — {title} | UTC",
            fontsize=14,
            fontweight="bold",
        )
        for ax in axes:
            ax.axvspan(start, stop, color="#e8eef5", zorder=0, label="_nolegend_")
            ax.grid(True, color="#d9dee4", linewidth=0.6, alpha=0.8)
            ax.set_axisbelow(True)
        axes[-1].xaxis.set_major_locator(
            mdates.AutoDateLocator(minticks=4, maxticks=10)
        )
        axes[-1].xaxis.set_major_formatter(
            mdates.DateFormatter("%d %b\n%H:%M", tz=mdates.UTC)
        )
        axes[-1].set_xlabel("Time (UTC); shading marks the original requested period")
        return fig, axes

    # Plot values directly, with no interpolation or smoothing. Each panel
    # provides a quick visual check for outliers, gaps and event timing.
    fig, a = panel("atmosphere", 4)
    a[0].plot(time, df.air_temperature, color="#c04b39", label="Air temperature")
    a[0].set_ylabel("Temperature\n(°C)")
    a[1].plot(time, df.relative_humidity, color="#3974a8", label="Relative humidity")
    a[1].set_ylabel("Humidity\n(%)")
    a[2].plot(
        time,
        df.mean_sea_level_pressure,
        color="#6b5591",
        label="Mean sea-level pressure",
    )
    a[2].set_ylabel("Pressure\n(hPa)")
    a[3].bar(
        time, df.precipitation, width=0.035, color="#398f9e", label="Preceding hour"
    )
    a[3].set_ylabel("Precipitation\n(mm / hour)")
    fig.savefig(output / "atmosphere.png")
    plt.close(fig)

    fig, a = panel("10 m wind", 3)
    a[0].plot(time, df.wind_speed, color="#246b8c", label="Speed")
    a[0].plot(
        time, df.wind_gust, color="#d36c31", linewidth=1, label="Gust, preceding hour"
    )
    a[0].set_ylabel("Speed\n(m s⁻¹)")
    a[0].legend(loc="upper right", ncol=2)
    a[1].plot(time, df.eastward_wind, label="Eastward", color="#20758a")
    a[1].plot(time, df.northward_wind, label="Northward", color="#a35274")
    a[1].axhline(0, color="#555555", linewidth=0.6)
    a[1].set_ylabel("Components\n(m s⁻¹)")
    a[1].legend(loc="upper right", ncol=2)
    # Points avoid drawing misleading lines across the 0/360-degree boundary.
    a[2].scatter(time, df.wind_from_direction, s=6, color="#355d8c")
    a[2].set_ylabel("Direction from\n(degrees)")
    a[2].set_yticks([0, 90, 180, 270, 360])
    a[2].set_ylim(-5, 365)
    fig.savefig(output / "wind.png")
    plt.close(fig)

    # The swell trace combines the primary and secondary spectral partitions;
    # the separate partition heights remain available in the data tables.
    fig, a = panel("sea state", 4)
    for key, label, colour in [
        ("significant_wave_height", "Total", "#246b8c"),
        ("significant_swell_height", "Swell", "#8d5b9e"),
        ("wind_wave_height", "Wind wave", "#d36c31"),
    ]:
        a[0].plot(time, df[key], label=label, color=colour)
    a[0].set_ylabel("Significant height\n(m)")
    a[0].legend(loc="upper right", ncol=3)
    a[1].plot(time, df.mean_wave_period, color="#248179", label="Mean Tm02")
    a[1].plot(time, df.peak_wave_period, color="#be6c30", label="Peak")
    a[1].set_ylabel("Period\n(s)")
    a[1].legend(loc="upper right", ncol=2)
    a[2].scatter(time, df.mean_wave_from_direction, s=6, color="#355d8c")
    a[2].set_ylabel("Direction from\n(degrees)")
    a[2].set_yticks([0, 90, 180, 270, 360])
    a[2].set_ylim(-5, 365)
    a[3].plot(time, df.eastward_stokes_drift, color="#20758a", label="Eastward")
    a[3].plot(time, df.northward_stokes_drift, color="#a35274", label="Northward")
    a[3].axhline(0, color="#555555", linewidth=0.6)
    a[3].set_ylabel("Stokes drift\n(m s⁻¹)")
    a[3].legend(loc="upper right", ncol=2)
    fig.savefig(output / "sea_state.png")
    plt.close(fig)
    print(f"Wrote visual checks to {output}")


if __name__ == "__main__":
    main()
