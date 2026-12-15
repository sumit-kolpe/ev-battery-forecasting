"""Raw sensor readings -> clean 10-second rows and one row per trip.

    python -m evbattery.pipeline                  # download the raw data, then build
    python -m evbattery.pipeline --raw path/      # use raw files you already have

The raw data holds one row per reading (car, time, signal id, value). DuckDB
averages it to one row per car per 10 seconds without loading it into pandas.
"""

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ZENODO_URL = "https://zenodo.org/records/17532823/files/electric-vehicle-uds-dataset-public.zip?download=1"
VEHICLES = ["CUP1", "CUP2", "CUP3", "CUP4", "CUP5", "ID1", "ID2"]
CAR_MODELS = {"ID": "VW ID.3", "CUP": "CUPRA Born"}

SIGNALS = {
    4: "speed", 900: "soc", 1200: "hv_voltage", 56: "hv_aux_power", 15: "ambient_temp", 43: "interior_temp",
    1209: "bat_temp", 1208: "bat_temp_min", 1272: "bat_inlet_temp", 1273: "bat_outlet_temp",
    1269: "coolant_temp", 961: "motor_temp", 1265: "rotor_temp", 1205: "ptc_current", 1207: "ptc_voltage",
}
VALID_RANGE = {
    "speed": (0, 200), "soc": (0, 100), "hv_voltage": (200, 500), "hv_aux_power": (-20000, 20000),
    "ambient_temp": (-40, 60), "interior_temp": (-40, 80), "bat_temp": (-40, 80), "bat_temp_min": (-40, 80),
    "bat_inlet_temp": (-40, 80), "bat_outlet_temp": (-40, 80), "coolant_temp": (-40, 120),
    "motor_temp": (-40, 200), "rotor_temp": (-40, 250),
}
# the logger writes 0 for these signals when it has no reading
ZERO_IS_MISSING = ["soc", "hv_voltage", "bat_temp", "bat_temp_min", "bat_inlet_temp", "bat_outlet_temp"]
SPIKE_LIMIT = {"bat_inlet_temp": 4, "bat_outlet_temp": 4, "coolant_temp": 4, "motor_temp": 6, "rotor_temp": 8,
               "ambient_temp": 4}
MAX_FILL_S = 60
# columns kept in the published driving table
DRIVING_COLUMNS = ["vehicle_id", "trip_id", "ts", "trip_elapsed_s", "speed", "accel_ms2", "dist_km", "soc",
                   "hv_aux_power", "ambient_temp", "bat_outlet_temp", "bat_temp"]


def download(raw_dir: Path) -> None:
    """Fetch the public dataset from Zenodo (about 620 MB) and keep the files we need."""
    needed = ["value_overview.csv", *(f"{v}.parquet" for v in VEHICLES)]
    if all((raw_dir / f).exists() for f in needed):
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "dataset.zip"
    if not archive.exists():
        print("Downloading about 620 MB from Zenodo ...")
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(ZENODO_URL, partial)
        partial.rename(archive)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if Path(name).name in needed and not name.startswith("__MACOSX"):
                with z.open(name) as src, open(raw_dir / Path(name).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def to_grid(raw_files: list[Path]) -> pd.DataFrame:
    """One row per car per 10 seconds, one column per signal."""
    files = [f.as_posix() for f in raw_files]
    columns = ", ".join(f"AVG(value) FILTER (WHERE value_id = {i}) AS {name}" for i, name in SIGNALS.items())
    return duckdb.sql(f"""
        SELECT vehicle_id, time_bucket(INTERVAL '10 seconds', CAST(time AS TIMESTAMP)) AS ts, {columns}
        FROM read_parquet({files})
        WHERE CAST(time AS TIMESTAMP) BETWEEN TIMESTAMP '2020-01-01' AND TIMESTAMP '2024-12-31'
          AND value_id IN ({", ".join(map(str, SIGNALS))}) AND value IS NOT NULL
        GROUP BY ALL ORDER BY vehicle_id, ts
    """).df()


def drop_invalid(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Set logger zeros and physically impossible values to missing."""
    df, log = df.copy(), {}
    for col, (low, high) in VALID_RANGE.items():
        zero = df[col].eq(0) if col in ZERO_IS_MISSING else pd.Series(False, index=df.index)
        outside = df[col].notna() & ~zero & ~df[col].between(low, high)
        df.loc[zero | outside, col] = np.nan
        log[col] = {"zeros": int(zero.sum()), "out_of_range": int(outside.sum())}
    return df, log


def drop_spikes(df: pd.DataFrame, centered: bool = False) -> tuple[pd.DataFrame, dict]:
    """Remove temperatures that jump away from the median of nearby rows.

    The default window looks backwards only, so a value is judged with the
    information a car would have at that moment. `centered=True` also looks 30
    seconds ahead, which is fine for describing past trips but not for forecasting.
    """
    df, log = df.copy(), {}
    for col, limit in SPIKE_LIMIT.items():
        median = df.groupby("vehicle_id")[col].transform(
            lambda s: s.rolling(7, center=centered, min_periods=3).median())
        spike = (df[col] - median).abs() > limit
        df.loc[spike, col] = np.nan
        log[col] = int(spike.sum())
    return df, log


def carry_forward(df: pd.DataFrame) -> pd.DataFrame:
    """Hold the last value for up to 60 seconds. Speed and pack temperature are never filled."""
    df = df.copy()
    for col in SIGNALS.values():
        if col in ("speed", "bat_temp", "bat_temp_min"):
            continue
        seen = df.ts.where(df[col].notna()).groupby(df.vehicle_id).ffill()
        filled = df.groupby("vehicle_id")[col].ffill()
        df[col] = filled.where((df.ts - seen).dt.total_seconds() <= MAX_FILL_S)
    return df


def add_motion(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    step = df.groupby("vehicle_id").ts.diff().dt.total_seconds()
    df["dist_km"] = df.speed.fillna(0) * 10 / 3600
    df["accel_ms2"] = (df.groupby("vehicle_id").speed.diff() / 3.6 / step).where(step <= 15)
    return df


def add_trips(df: pd.DataFrame, moving_kmh=2, max_stop_s=300, min_s=120, min_km=0.5) -> pd.DataFrame:
    """Label trips: movement with stops under 5 minutes, at least 2 minutes and 0.5 km long."""
    df = df.copy()
    df["trip_id"] = None
    for car, g in df.groupby("vehicle_id"):
        moving = g.ts[g.speed > moving_kmh]
        if moving.empty:
            continue
        span = moving.groupby(moving.diff().dt.total_seconds().gt(max_stop_s).cumsum()).agg(["min", "max"])
        idx = np.searchsorted(span["min"].to_numpy(), g.ts.to_numpy(), side="right") - 1
        inside = (idx >= 0) & (g.ts.to_numpy() <= span["max"].to_numpy()[np.clip(idx, 0, None)])
        part = pd.Series(np.where(inside, idx, -1), index=g.index)
        long_enough = (span["max"] - span["min"]).dt.total_seconds().to_numpy() + 10 >= min_s
        km = g.dist_km.groupby(part).sum().reindex(range(len(span)), fill_value=0).to_numpy()
        kept = np.flatnonzero(long_enough & (km >= min_km))
        df.loc[g.index, "trip_id"] = part.map({k: f"{car}_{i:04d}" for i, k in enumerate(kept, start=1)})
    start = df.groupby("trip_id").ts.transform("min")
    df["trip_elapsed_s"] = (df.ts - start).dt.total_seconds()
    return df


def summarize_trips(driving: pd.DataFrame) -> pd.DataFrame:
    """One row per trip. Energy is battery % per 100 km, because the cars log no kWh."""
    d = driving.assign(stopped=driving.speed <= 2, accel_abs=driving.accel_ms2.abs(),
                       moving_speed=driving.speed.where(driving.speed > 2))
    g = d.groupby("trip_id")
    t = pd.DataFrame({
        "vehicle_id": g.vehicle_id.first(), "start_ts": g.ts.min(), "end_ts": g.ts.max(),
        "distance_km": g.dist_km.sum(), "speed_mean_moving": g.moving_speed.mean(), "speed_max": g.speed.max(),
        "speed_std": g.speed.std(), "stop_fraction": g.stopped.mean(), "accel_abs_mean": g.accel_abs.mean(),
        "accel_p95": g.accel_ms2.quantile(0.95), "decel_p05": g.accel_ms2.quantile(0.05),
        "soc_start": g.soc.first(), "soc_end": g.soc.last(), "ambient_temp_mean": g.ambient_temp.mean(),
        "hv_aux_power_mean": g.hv_aux_power.mean(),
    })
    t["duration_min"] = (t.end_ts - t.start_ts).dt.total_seconds() / 60 + 10 / 60
    t["soc_per_100km"] = 100 * (t.soc_start - t.soc_end) / t.distance_km
    # battery % is logged in 0.4-point steps, so short trips are mostly rounding noise
    t["energy_valid"] = (t.distance_km >= 5) & t.soc_per_100km.between(5, 100)
    t["car_model"] = t.vehicle_id.str.extract(r"^(ID|CUP)\d+$", expand=False).map(CAR_MODELS)
    return t.reset_index()


def build(raw_files: list[Path], centered_spikes: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run every step. Returns (driving rows, trips, log of what was removed)."""
    grid = to_grid(raw_files)
    clean, invalid = drop_invalid(grid)
    clean, spikes = drop_spikes(clean, centered_spikes)
    clean = add_trips(add_motion(carry_forward(clean)))
    driving = clean[clean.trip_id.notna()].reset_index(drop=True)
    trips = summarize_trips(driving)
    log = {"rows_10s": len(grid), "driving_rows": len(driving), "trips": len(trips), "invalid": invalid, "spikes": spikes}
    return driving, trips, log


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=DATA / "raw")
    raw_dir = parser.parse_args().raw
    download(raw_dir)
    files = [raw_dir / f"{v}.parquet" for v in VEHICLES]
    driving, trips, log = build(files)
    count = duckdb.sql(f"SELECT COUNT(*) AS n FROM read_parquet({[f.as_posix() for f in files]})").df()
    log = {"raw_readings": int(count.n[0]), **log}
    driving = driving[DRIVING_COLUMNS]
    floats = driving.select_dtypes("float64").columns
    driving = driving.astype(dict.fromkeys(floats, "float32"))
    driving.to_parquet(DATA / "driving_10s.parquet", index=False, compression="zstd")
    trips.to_parquet(DATA / "trips.parquet", index=False, compression="zstd")
    (DATA / "pipeline_log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(json.dumps({k: v for k, v in log.items() if not isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()
