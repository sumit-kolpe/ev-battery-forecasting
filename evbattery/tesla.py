"""Does the cold-weather penalty hold on a different car? A Tesla Model 3 from a second public dataset.

    python -m evbattery.tesla

The two datasets measure energy differently (battery % against Wh), so each fleet is
compared with its own reference band. Writes reports/tesla_results.json.
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evbattery.evaluate import cluster_bootstrap
from evbattery.pipeline import DATA, ROOT

TEMP_BINS = [-50, 0, 5, 10, 15, 20, 25, 60]
TEMP_LABELS = ["below 0", "0 to 5", "5 to 10", "10 to 15", "15 to 20", "20 to 25", "above 25"]
SPEED_BINS, SPEED_LABELS = [0, 30, 50, 70, 90, 300], ["below 30", "30 to 50", "50 to 70", "70 to 90", "above 90"]


def number(text: pd.Series) -> pd.Series:
    """'215 Wh/km' -> 215.0 and '-3.1 °C' -> -3.1"""
    return pd.to_numeric(text.astype(str).str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce")


def load_drives() -> tuple[pd.DataFrame, int]:
    """Drives of at least 5 km with believable consumption, plus the number before filtering."""
    raw = pd.read_csv(DATA / "tesla_drives.csv")
    d = pd.DataFrame({"start": pd.to_datetime(raw["start_date_ts"], unit="ms"), "km": number(raw["Distance"]),
                      "temp": number(raw["Temp"]), "speed": number(raw["Ø Speed"]),
                      "energy": number(raw["Ø Consumption (net)"])})
    keep = (d.km >= 5) & (d.speed > 0) & d.energy.between(80, 500) & d.temp.notna()
    return d[keep].sort_values("start").reset_index(drop=True), len(raw)


def load_fleet() -> pd.DataFrame:
    """The ID.3 and CUPRA Born trips with the same columns."""
    t = pd.read_parquet(DATA / "trips.parquet")
    t = t[t.energy_valid & t.ambient_temp_mean.notna()]
    speed = pd.read_parquet(DATA / "driving_10s.parquet", columns=["trip_id", "speed"]).groupby("trip_id").speed.mean()
    return pd.DataFrame({"car": t.vehicle_id, "start": t.start_ts, "temp": t.ambient_temp_mean,
                         "speed": t.trip_id.map(speed), "energy": t.soc_per_100km}).reset_index(drop=True)


def relative(energy: pd.Series, by: pd.Series, bins: list, labels: list, reference: str) -> pd.Series:
    """Median energy per band as a percentage of the reference band."""
    median = energy.groupby(pd.cut(by, bins, labels=labels), observed=False).median()
    return 100 * median / median[reference]


def penalty(d: pd.DataFrame, by: str, high: tuple, reference: tuple) -> list[float]:
    """Extra median energy (%) in one band against another, resampling whole car-weeks."""
    energy, x = d.energy.to_numpy(), d[by].to_numpy()

    def extra(i):
        e, v = energy[i], x[i]
        a, b = e[(v > high[0]) & (v <= high[1])], e[(v > reference[0]) & (v <= reference[1])]
        return 100 * (np.median(a) / np.median(b) - 1) if len(a) and len(b) else np.nan

    week = d.start.dt.to_period("W").astype(str)
    groups = week + d.car if "car" in d else week
    draws = cluster_bootstrap(extra, groups)
    return [float(extra(np.arange(len(d)))), *draws]


def main():
    tesla, n_raw = load_drives()
    fleet = load_fleet()
    result = {"tesla_drives_raw": n_raw, "tesla_drives": len(tesla), "fleet_trips": len(fleet)}
    for name, d in [("tesla", tesla), ("fleet", fleet)]:
        result[name] = {
            "rho_temperature": float(spearmanr(d.energy, d.temp)[0]),
            "cold_penalty_pct": penalty(d, "temp", (-50, 0), (15, 20)),
            "cool_penalty_pct": penalty(d, "temp", (-50, 5), (15, 20)),
            "speed_penalty_pct": penalty(d, "speed", (90, 300), (50, 70)),
            "drives_below_0": int((d.temp <= 0).sum()), "drives_below_5": int((d.temp <= 5).sum()),
            "by_temperature": relative(d.energy, d.temp, TEMP_BINS, TEMP_LABELS, "15 to 20").round(1).to_dict(),
            "by_speed": relative(d.energy, d.speed, SPEED_BINS, SPEED_LABELS, "50 to 70").round(1).to_dict()}

    cap = pd.read_csv(DATA / "tesla_battery_capacity.csv")
    kwh = number(cap["Battery Capacity"])
    first, last = kwh.head(10).median(), kwh.tail(10).median()      # single readings are noisy
    cold = result["tesla"]["cold_penalty_pct"][0]
    result["range"] = {"capacity_first_kwh": float(first), "capacity_last_kwh": float(last),
                       "km_between": int(cap.Mileage.iloc[-1] - cap.Mileage.iloc[0]),
                       "range_loss_ageing_pct": float(100 * (1 - last / first)),
                       "range_loss_cold_pct": float(100 * (1 - 1 / (1 + cold / 100)))}
    (ROOT / "reports" / "tesla_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
