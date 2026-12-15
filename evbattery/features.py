"""Model tables. Every feature uses only data recorded up to the moment of the forecast."""

import numpy as np
import pandas as pd

HORIZON_S = 300          # forecast 5 minutes ahead
TOLERANCE_S = 20         # the future reading may be up to 20 s off the 5-minute mark
MAX_AGE_S = 600          # ignore moments whose latest battery reading is older than this
THERMAL_FEATURES = ["temp_now", "temp_age_s", "speed_mean_5m", "speed_max_5m", "accel_abs_5m", "aux_power_5m",
                    "ambient_temp", "bat_outlet_temp", "soc", "trip_elapsed_min"]
SEQUENCE_SIGNALS = ["speed", "accel_abs", "hv_aux_power", "ambient_temp", "bat_outlet_temp", "soc"]
ENERGY_FEATURES = ["speed_mean", "speed_std", "speed_max", "stop_fraction", "accel_abs", "accel_p95", "ambient_temp",
                   "aux_power", "outlet_temp", "soc_start", "soc_used", "start_hour", "month_sin", "month_cos", "is_id3"]


def thermal_table(driving: pd.DataFrame, every_s: int = 30) -> pd.DataFrame:
    """One row per forecast moment with the battery temperature change over the next 5 minutes."""
    d = driving.sort_values(["trip_id", "ts"]).reset_index(drop=True)
    trip = d.trip_id
    d["accel_abs"] = d.accel_ms2.abs()
    d["trip_elapsed_min"] = d.trip_elapsed_s / 60
    d["temp_now"] = d.groupby("trip_id").bat_temp.ffill()
    d["temp_age_s"] = (d.ts - d.ts.where(d.bat_temp.notna()).groupby(trip).ffill()).dt.total_seconds()

    window = d.set_index("ts").groupby("trip_id")
    for name, col, stat in [("speed_mean_5m", "speed", "mean"), ("speed_max_5m", "speed", "max"),
                            ("accel_abs_5m", "accel_abs", "mean"), ("aux_power_5m", "hv_aux_power", "mean")]:
        d[name] = window[col].rolling("300s").agg(stat).to_numpy()

    real = d.loc[d.bat_temp.notna(), ["trip_id", "ts", "bat_temp"]].rename(
        columns={"ts": "ts_future", "bat_temp": "temp_future"}).sort_values("ts_future")
    ask = d[["trip_id"]].assign(ts_future=d.ts + pd.Timedelta(seconds=HORIZON_S), row=d.index).sort_values("ts_future")
    hit = pd.merge_asof(ask, real, on="ts_future", by="trip_id", direction="nearest",
                        tolerance=pd.Timedelta(seconds=TOLERANCE_S))
    d["temp_future"] = hit.set_index("row").temp_future

    keep = (d.temp_future.notna() & d.temp_now.notna() & (d.temp_age_s <= MAX_AGE_S)
            & (d.trip_elapsed_s >= HORIZON_S) & (d.ts.dt.second % every_s == 0))
    out = d.loc[keep, ["vehicle_id", "trip_id", "ts", *THERMAL_FEATURES, "temp_future"]].reset_index(drop=True)
    out["change"] = (out.temp_future - out.temp_now).round(3)      # avoids float noise at the 1 degree event limit
    return out


def sequences(driving: pd.DataFrame, table: pd.DataFrame, steps: int = 30) -> np.ndarray:
    """The raw last 5 minutes before each forecast moment: (rows, steps, signals), oldest first."""
    by_time = driving.assign(accel_abs=driving.accel_ms2.abs()).set_index(["trip_id", "ts"])[SEQUENCE_SIGNALS]
    frames = [by_time.reindex(pd.MultiIndex.from_arrays([table.trip_id, table.ts - pd.Timedelta(seconds=10 * lag)])).to_numpy()
              for lag in range(steps - 1, -1, -1)]
    return np.stack(frames, axis=1).astype("float32")


def energy_table(driving: pd.DataFrame, trips: pd.DataFrame, early_s: int = 300) -> pd.DataFrame:
    """One row per trip: the first 5 minutes as features, energy use over the rest as the target."""
    e = driving[driving.trip_elapsed_s < early_s]
    e = e.assign(moving=e.speed > 2, abs_accel=e.accel_ms2.abs())
    g = e.groupby("trip_id")
    f = pd.DataFrame({
        "speed_mean": g.speed.mean(), "speed_std": g.speed.std(), "speed_max": g.speed.max(),
        "stop_fraction": 1 - g.moving.mean(), "accel_abs": g.abs_accel.mean(), "accel_p95": g.accel_ms2.quantile(0.95),
        "ambient_temp": g.ambient_temp.mean(), "aux_power": g.hv_aux_power.mean(), "outlet_temp": g.bat_outlet_temp.mean(),
        "soc_start": g.soc.first(), "soc_5min": g.soc.last(), "early_km": g.dist_km.sum(),
    }).reset_index()
    t = trips[["trip_id", "vehicle_id", "car_model", "start_ts", "distance_km", "duration_min", "soc_end"]].merge(f, on="trip_id")
    month = 2 * np.pi * t.start_ts.dt.month / 12
    t = t.assign(soc_used=t.soc_start - t.soc_5min, rest_km=t.distance_km - t.early_km, start_hour=t.start_ts.dt.hour,
                 month_sin=np.sin(month), month_cos=np.cos(month), is_id3=(t.car_model == "VW ID.3").astype(int))
    t["rest_soc_per_100km"] = 100 * (t.soc_5min - t.soc_end) / t.rest_km
    keep = (t.duration_min > 10) & (t.rest_km >= 5) & t.rest_soc_per_100km.between(5, 100)
    return t[keep].reset_index(drop=True)
