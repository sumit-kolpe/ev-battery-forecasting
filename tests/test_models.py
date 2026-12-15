import json

import numpy as np
import pandas as pd
import pytest

from evbattery.evaluate import cluster_bootstrap, latest_share, shuffle_within, trip_start
from evbattery.features import THERMAL_FEATURES, energy_table, thermal_table
from evbattery.pipeline import DATA, ROOT
from evbattery.tesla import load_drives, number, penalty
from evbattery.thermal import alarm_report, conformal_intervals, improvement, unseen_cars, xgb


@pytest.fixture(scope="module")
def driving():
    return pd.read_parquet(DATA / "driving_10s.parquet")


@pytest.fixture(scope="module")
def table(driving):
    return thermal_table(driving)


@pytest.fixture(scope="module")
def saved():
    return json.loads((ROOT / "reports" / "thermal_results.json").read_text())


@pytest.fixture(scope="module")
def split(table):
    held_out = latest_share(trip_start(table), table.vehicle_id)
    return table[~held_out], table[held_out]


def test_features_do_not_change_when_the_future_changes(driving, table):
    """Overwrite everything after one forecast moment and rebuild the features for that moment."""
    row = table[table.trip_id == table.trip_id.value_counts().index[0]].iloc[10]
    trip = driving[driving.trip_id == row.trip_id].copy()
    later = trip.ts > row.ts
    trip.loc[later, ["speed", "accel_ms2", "hv_aux_power", "ambient_temp", "bat_outlet_temp", "soc"]] = 999.0
    trip.loc[later & trip.bat_temp.notna(), "bat_temp"] = 999.0
    again = thermal_table(trip).set_index("ts").loc[row.ts]
    np.testing.assert_allclose(again[THERMAL_FEATURES].astype(float), row[THERMAL_FEATURES].astype(float))


def test_test_trips_are_later_and_never_shared(split):
    train, test = split
    assert not set(train.trip_id) & set(test.trip_id)
    for car in train.vehicle_id.unique():
        assert train.ts[train.vehicle_id == car].max() < test.ts[test.vehicle_id == car].min()


def test_energy_features_come_from_the_first_five_minutes(driving):
    trips = pd.read_parquet(DATA / "trips.parquet")
    changed = driving.copy()
    changed.loc[changed.trip_elapsed_s >= 300, ["speed", "hv_aux_power", "ambient_temp"]] = 0.0
    cols = ["speed_mean", "speed_max", "aux_power", "ambient_temp"]
    a, b = energy_table(driving, trips), energy_table(changed, trips)
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_saved_forecast_scores_reproduce(split, saved):
    train, test = split
    model = xgb(saved["xgb_params"]).fit(train[THERMAL_FEATURES], train.change)
    now = improvement(test.change, model.predict(test[THERMAL_FEATURES]), test.trip_id)
    assert now["persistence_mae"] == pytest.approx(saved["models"]["XGBoost"]["persistence_mae"])
    assert now["mae"] == pytest.approx(saved["models"]["XGBoost"]["mae"], abs=0.01)


def test_unseen_car_result_reproduces(table, saved):
    now = unseen_cars(table, saved["xgb_params"])[-1]
    assert now["improvement_pct"] == pytest.approx(saved["unseen_cars"][-1]["improvement_pct"], abs=2)


def test_intervals_cover_about_ninety_percent(split, saved):
    low, high, _ = conformal_intervals(*split, saved["xgb_params"])
    assert (low < high).all()
    assert 0.87 < split[1].change.between(low, high).mean() < 0.97


def test_alarm_counts_episodes_not_moments():
    ts = pd.date_range("2022-01-01", periods=8, freq="30s")
    t = pd.DataFrame({"trip_id": "a", "ts": ts, "change": [0, 2, 2, 0, 0, 0, 0, 2.0]})
    r = alarm_report(t, np.array([0, 0, 1, 0, 1, 0, 0, 0]), 0.5)
    assert (r["episodes"], r["episodes_caught"], r["alarm_episodes"], r["false_alarm_episodes"]) == (2, 1, 1, 0)


def test_bootstrap_and_shuffle_respect_groups():
    groups = np.array(["a", "a", "b", "b"])
    low, high = cluster_bootstrap(lambda i: float(len(i)), groups, n_boot=50)
    assert low == high == 4
    out = shuffle_within(np.array([1, 2, 10, 20]), groups, np.random.default_rng(0))
    assert set(out[:2]) == {1, 2} and set(out[2:]) == {10, 20}


def test_tesla_units_are_parsed_and_filtered():
    assert number(pd.Series(["215 Wh/km", "-3.1 °C", "n/a"])).tolist()[:2] == [215.0, -3.1]
    drives, raw = load_drives()
    assert (raw, len(drives)) == (2711, 1089)
    assert drives.km.min() >= 5 and drives.energy.between(80, 500).all()


def test_penalty_compares_the_two_bands():
    d = pd.DataFrame({"temp": [-5.0] * 20 + [18.0] * 20, "energy": [150.0] * 20 + [100.0] * 20,
                      "start": pd.date_range("2022-01-01", periods=40, freq="7D")})
    assert penalty(d, "temp", (-50, 0), (15, 20)) == pytest.approx([50, 50, 50])
