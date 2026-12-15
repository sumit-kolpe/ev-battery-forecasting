"""The pipeline runs on a small invented car, so these tests need no download."""

import numpy as np
import pandas as pd
import pytest

from evbattery.pipeline import SIGNALS, add_motion, add_trips, build, carry_forward, drop_spikes


@pytest.fixture(scope="module")
def raw_file(tmp_path_factory):
    """One car: a 20-minute drive at 36 km/h with a 1-minute stop, a long park, then a 1-minute parking move."""
    sec = np.arange(0, 7200)
    speed = np.where((sec < 1200) & ~((sec >= 600) & (sec < 660)), 36.0, 0.0)
    speed[(sec >= 5000) & (sec < 5060)] = 10.0
    ts = pd.Timestamp("2022-01-01 08:00") + pd.to_timedelta(sec, unit="s")
    code = {name: i for i, name in SIGNALS.items()}
    parts = [pd.DataFrame({"time": ts, "value_id": code["speed"], "value": speed}),
             pd.DataFrame({"time": ts[::10], "value_id": code["soc"], "value": 80 - sec[::10] / 600}),
             pd.DataFrame({"time": ts[::10], "value_id": code["ambient_temp"], "value": 5.0}),
             pd.DataFrame({"time": ts[::300], "value_id": code["bat_temp"], "value": 20.0}),
             pd.DataFrame({"time": [ts[100]], "value_id": code["bat_temp"], "value": 0.0}),
             pd.DataFrame({"time": [pd.Timestamp("2087-03-07")], "value_id": code["speed"], "value": 50.0})]
    path = tmp_path_factory.mktemp("raw") / "CUP1.parquet"
    pd.concat(parts).assign(vehicle_id="CUP1").to_parquet(path)
    return path


def test_short_stops_stay_in_the_trip_and_parking_moves_are_dropped(raw_file):
    driving, trips, _ = build([raw_file])
    assert len(trips) == 1
    assert trips.duration_min[0] == pytest.approx(20)
    assert trips.distance_km[0] == pytest.approx(36 * 19 / 60)
    assert trips.car_model[0] == "CUPRA Born"
    assert driving.ts.dt.year.eq(2022).all()        # the 2087 clock error is gone


def test_logger_zeros_are_removed_and_battery_temperature_is_never_filled(raw_file):
    driving, _, log = build([raw_file])
    assert log["invalid"]["bat_temp"]["zeros"] == 1
    assert driving.bat_temp.notna().sum() == 4      # one reading every 5 minutes


def frame(col, values):
    n = len(values)
    df = pd.DataFrame({"vehicle_id": "ID1", "ts": pd.date_range("2022-01-01", periods=n, freq="10s")})
    for name in SIGNALS.values():
        df[name] = np.nan
    df[col] = values
    return df


def test_default_spike_filter_ignores_the_future():
    values = [20.0] * 10
    changed = values.copy()
    changed[7:] = [30.0] * 3
    a = drop_spikes(frame("bat_outlet_temp", values))[0].bat_outlet_temp[:7]
    b = drop_spikes(frame("bat_outlet_temp", changed))[0].bat_outlet_temp[:7]
    pd.testing.assert_series_equal(a, b)


def test_spike_is_removed():
    out, log = drop_spikes(frame("bat_outlet_temp", [20, 20, 20, 20, 60, 20, 20]))
    assert log["bat_outlet_temp"] == 1 and np.isnan(out.bat_outlet_temp[4])


def test_carry_forward_stops_after_60_seconds():
    out = carry_forward(frame("soc", [50.0] + [np.nan] * 9))
    assert out.soc.notna().sum() == 7


def test_a_car_that_never_moves_has_no_trips():
    assert add_trips(add_motion(frame("speed", [0.0] * 50))).trip_id.isna().all()
