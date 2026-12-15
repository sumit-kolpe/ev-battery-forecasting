"""Battery temperature 5 minutes ahead: model comparison, robustness checks and a heat-up alarm.

    python -m evbattery.thermal

Writes reports/thermal_results.json and reports/thermal_predictions.parquet.
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from evbattery.evaluate import cluster_bootstrap, latest_share, mae, trip_start
from evbattery.features import THERMAL_FEATURES as X_COLS
from evbattery.features import sequences, thermal_table
from evbattery.pipeline import DATA, ROOT

EVENT_C = 1.0            # a heat-up is a rise of at least 1 degree in the forecast window
AGE_BANDS = [(0, 60, "up to 1 min"), (61, 300, "1 to 5 min"), (301, 600, "5 to 10 min")]


def ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1000))


def xgb(params: dict, **extra) -> XGBRegressor:
    return XGBRegressor(**params, random_state=0, n_jobs=2, **extra)


def tune(train: pd.DataFrame) -> tuple[dict, float]:
    """Random search with folds grouped by trip. Depth is capped to keep the trees simple."""
    search = RandomizedSearchCV(
        XGBRegressor(random_state=0, n_jobs=2),
        {"n_estimators": randint(200, 800), "learning_rate": loguniform(0.01, 0.2), "max_depth": randint(2, 6),
         "min_child_weight": randint(1, 20), "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.6, 0.4)},
        n_iter=20, cv=GroupKFold(5), scoring="neg_mean_absolute_error", random_state=0)
    search.fit(train[X_COLS], train.change, groups=train.trip_id)
    best = {k: round(float(v), 4) if isinstance(v, float) else int(v) for k, v in search.best_params_.items()}
    return best, -search.best_score_


def improvement(y, pred, groups) -> dict:
    """Percent lower MAE than 'no change', with an interval that resamples whole trips."""
    y, pred = np.asarray(y), np.asarray(pred)
    gain = lambda i: 100 * (1 - np.abs(y[i] - pred[i]).sum() / np.abs(y[i]).sum())  # noqa: E731
    low, high = cluster_bootstrap(gain, groups)
    return {"persistence_mae": mae(y, 0), "mae": mae(y, pred), "improvement_pct": float(gain(np.arange(len(y)))),
            "ci_low": low, "ci_high": high, "rows": len(y)}


def unseen_cars(table: pd.DataFrame, params: dict) -> list[dict]:
    """Train on six cars and forecast the seventh, for every car. The last row pools all seven."""
    rows, pooled = [], []
    for car in sorted(table.vehicle_id.unique()):
        train, test = table[table.vehicle_id != car], table[table.vehicle_id == car]
        r = ridge().fit(train[X_COLS], train.change).predict(test[X_COLS])
        x = xgb(params).fit(train[X_COLS], train.change).predict(test[X_COLS])
        rows.append({"car": car, **improvement(test.change, x, test.trip_id), "ridge_mae": mae(test.change, r)})
        pooled.append(test[["trip_id", "change"]].assign(pred=x, ridge=r))
    a = pd.concat(pooled)
    rows.append({"car": "All cars", **improvement(a.change, a.pred, a.trip_id), "ridge_mae": mae(a.change, a.ridge)})
    return rows


def conformal_intervals(train: pd.DataFrame, test: pd.DataFrame, params: dict, level: float = 0.9):
    """Conformalized quantile regression.

    Quantile models are fitted on each car's earlier training trips, then widened or
    narrowed by the amount needed to reach the target level on its later training trips.
    """
    later = latest_share(trip_start(train), train.vehicle_id, 0.25)
    fit, cal = train[~later], train[later]
    tail = (1 - level) / 2
    q = {a: xgb(params, objective="reg:quantileerror", quantile_alpha=a).fit(fit[X_COLS], fit.change)
         for a in (tail, 1 - tail)}
    miss = np.maximum(q[tail].predict(cal[X_COLS]) - cal.change, cal.change - q[1 - tail].predict(cal[X_COLS]))
    adjust = float(np.quantile(miss, min(1, np.ceil((len(cal) + 1) * level) / len(cal)), method="higher"))
    low, high = q[tail].predict(test[X_COLS]), q[1 - tail].predict(test[X_COLS])
    return low - adjust, high + adjust, float(((test.change >= low) & (test.change <= high)).mean())


def episodes(table: pd.DataFrame, flag: np.ndarray, gap_s: int = 120) -> pd.Series:
    """Number consecutive flagged moments. A new episode starts after a 2-minute gap or a new trip."""
    f = table.loc[flag, ["trip_id", "ts"]].sort_values(["trip_id", "ts"])
    new = (f.trip_id != f.trip_id.shift()) | (f.ts.diff().dt.total_seconds() > gap_s)
    return new.cumsum()


def alarm_report(test: pd.DataFrame, score: np.ndarray, cutoff: float) -> dict:
    """Judge the alarm per moment and per heat-up episode, which is what an operator would notice."""
    event, alarm = (test.change >= EVENT_C).to_numpy(), np.asarray(score) >= cutoff
    ep = episodes(test, event)
    caught = pd.Series(alarm, index=test.index).loc[ep.index].groupby(ep).any()
    false = episodes(test, alarm)
    real = pd.Series(event, index=test.index).loc[false.index].groupby(false).any()
    return {"pr_auc": float(average_precision_score(event, score)), "precision": float(event[alarm].mean()),
            "recall": float(alarm[event].mean()), "cutoff": float(cutoff), "episodes": int(len(caught)),
            "episodes_caught": int(caught.sum()), "alarm_episodes": int(len(real)), "false_alarm_episodes": int((~real).sum()),
            "hours_scored": len(test) * 30 / 3600}


def best_f1_cutoff(event, score) -> float:
    precision, recall, cut = precision_recall_curve(event, score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(cut[np.argmax(f1[:-1])])


def main():
    driving = pd.read_parquet(DATA / "driving_10s.parquet")
    table = thermal_table(driving)
    held_out = latest_share(trip_start(table), table.vehicle_id)
    train, test = table[~held_out], table[held_out].copy()
    params, cv_mae = tune(train)

    preds = {"Ridge": ridge().fit(train[X_COLS], train.change).predict(test[X_COLS]),
             "XGBoost": xgb(params).fit(train[X_COLS], train.change).predict(test[X_COLS])}
    try:
        from evbattery.lstm import fit_predict
        preds["LSTM autoencoder"] = fit_predict(sequences(driving, table), table, held_out)
    except ImportError:
        print("torch is not installed, so the LSTM is skipped")

    result = {"rows": len(table), "trips": table.trip_id.nunique(), "train_rows": len(train), "test_rows": len(test),
              "xgb_params": params, "xgb_cv_mae": cv_mae,
              "models": {k: improvement(test.change, p, test.trip_id) for k, p in preds.items()}}

    best = preds["XGBoost"]
    result["by_reading_age"] = [
        {"age": label, **improvement(test.change[m], best[m.to_numpy()], test.trip_id[m])}
        for lo, hi, label in AGE_BANDS for m in [test.temp_age_s.between(lo, hi)]]
    result["unseen_cars"] = unseen_cars(table, params)

    low, high, raw = conformal_intervals(train, test, params)
    low, high = np.minimum(low, best), np.maximum(high, best)      # separate models, so keep the forecast inside
    inside = (test.change >= low) & (test.change <= high)
    result["intervals"] = {"target": 0.9, "coverage": float(inside.mean()), "coverage_before_calibration": raw,
                           "median_width": float(np.median(high - low)),
                           "coverage_by_car": inside.groupby(test.vehicle_id).mean().round(3).to_dict()}

    event = train.change >= EVENT_C
    cv = GroupKFold(5)
    cv_xgb = cross_val_predict(xgb(params), train[X_COLS], train.change, cv=cv, groups=train.trip_id)
    result["alarm"] = {
        "event_share": float((test.change >= EVENT_C).mean()),
        "Speed rule": alarm_report(test, test.speed_max_5m.fillna(0), best_f1_cutoff(event, train.speed_max_5m.fillna(0))),
        "XGBoost forecast": alarm_report(test, best, best_f1_cutoff(event, cv_xgb))}

    out = test[["vehicle_id", "trip_id", "ts", "temp_now", "temp_age_s", "temp_future", "change"]].assign(
        **{k.split()[0].lower(): v for k, v in preds.items()}, low90=low, high90=high)
    out.to_parquet(ROOT / "reports" / "thermal_predictions.parquet", index=False)
    (ROOT / "reports" / "thermal_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
