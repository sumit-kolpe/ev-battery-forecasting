"""Charts for the README and the notebook.   python -m evbattery.figures"""

import json

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.dates import DateFormatter

from evbattery.pipeline import DATA, ROOT

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, REST = "#191919", "#666666", "#e6e6e6", "#c9ced6"
REPORTS = ROOT / "reports"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14, "axes.axisbelow": True,
    "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight",
})


def results(name: str) -> dict:
    return json.loads((REPORTS / f"{name}_results.json").read_text())


def _ranges(rows, label_key, title, highlight=None):
    """Improvement with its 95% interval, one line per row."""
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(rows) + 1.4))
    for i, r in enumerate(rows):
        color = BLUE if highlight is None or r[label_key] == highlight else MUTED
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.scatter(r["improvement_pct"], i, s=55, color=color, zorder=3)
        ax.annotate(f"{r['improvement_pct']:.0f}%", (r["improvement_pct"], i), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(rows)), [f"{r[label_key]} ({r['rows']:,} forecasts)" for r in rows])
    ax.invert_yaxis()
    ax.margins(y=0.12)
    ax.set_title(title)
    ax.set_xlabel("Lower error than assuming no change (%), with 95% interval")
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID)
    return fig


def plot_unseen_cars():
    title = "The forecast also works on cars it was never trained on"
    return _ranges(results("thermal")["unseen_cars"], "car", title, "All cars")


def plot_reading_age():
    rows = [{**r, "label": f"Reading {r['age']} old"} for r in results("thermal")["by_reading_age"]]
    return _ranges(rows, "label", "The gain is largest when the last battery reading is old")


def plot_example_trip(trip_id: str | None = None):
    p = pd.read_parquet(REPORTS / "thermal_predictions.parquet")
    if trip_id is None:          # the test trip with the most forecasts among those that warm up noticeably
        g = p.groupby("trip_id").temp_future
        spread = g.max() - g.min()
        trip_id = g.size()[spread > 5].idxmax()
    t = p[p.trip_id == trip_id]
    when = t.ts + pd.Timedelta(minutes=5)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.errorbar(when, t.temp_now + t.xgboost, yerr=[t.xgboost - t.low90, t.high90 - t.xgboost], fmt="none",
                ecolor=BLUE, alpha=0.25, lw=3, label="90% interval")
    ax.scatter(when, t.temp_now + t.xgboost, color=BLUE, s=22, label="Forecast made 5 minutes earlier", zorder=3)
    ax.scatter(when, t.temp_future, color=INK, s=12, label="Measured", zorder=4)
    ax.set_title(f"One test trip: forecast and measured battery temperature ({trip_id})")
    ax.set_ylabel("Battery temperature (°C)")
    ax.xaxis.set_major_formatter(DateFormatter("%H:%M"))
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3)
    return fig


def plot_energy_temperature():
    t = pd.read_parquet(DATA / "trips.parquet")
    t = t[t.energy_valid & t.ambient_temp_mean.notna()]
    g = t.groupby(pd.qcut(t.ambient_temp_mean, 10), observed=True)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.scatter(t.ambient_temp_mean, t.soc_per_100km, s=9, color=REST, label="Trip")
    ax.plot(g.ambient_temp_mean.median(), g.soc_per_100km.median(), color=BLUE, lw=2, marker="o",
            label="Median by temperature decile")
    ax.set_title("Trips use more battery in the cold")
    ax.set_xlabel("Mean outside temperature (°C)")
    ax.set_ylabel("Battery % per 100 km")
    ax.set_ylim(0, 80)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="upper right")
    return fig


def plot_tesla():
    r = results("tesla")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for key, label, color in [("fleet", "ID.3 and CUPRA Born", BLUE), ("tesla", "Tesla Model 3", ORANGE)]:
        band = r[key]["by_temperature"]
        ax.plot(list(band), list(band.values()), color=color, lw=2, marker="o", label=label)
    ax.axhline(100, color=INK, lw=1)
    ax.set_title("Cold weather raises energy use on both fleets")
    ax.set_xlabel("Outside temperature (°C)")
    ax.set_ylabel("Median energy per km (15 to 20 °C = 100)")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="upper right")
    return fig


def main():
    plt.switch_backend("Agg")
    (REPORTS / "figures").mkdir(exist_ok=True)
    for name, plot in {"unseen_cars": plot_unseen_cars, "reading_age": plot_reading_age, "example_trip": plot_example_trip,
                       "energy_temperature": plot_energy_temperature, "tesla_comparison": plot_tesla}.items():
        fig = plot()
        fig.savefig(REPORTS / "figures" / f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
