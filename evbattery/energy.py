"""Energy use: what the rest of a trip will cost, and how temperature and driving style relate to it.

    python -m evbattery.energy

Writes reports/energy_results.json.
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evbattery.evaluate import cluster_bootstrap, latest_share, mae, shuffle_within
from evbattery.features import ENERGY_FEATURES as X_COLS
from evbattery.features import energy_table
from evbattery.pipeline import DATA, ROOT

TARGET = "rest_soc_per_100km"
STYLE_FEATURES = ["speed_mean_moving", "speed_std", "stop_fraction", "accel_abs_mean", "accel_p95", "decel_p05",
                  "duration_min"]
STYLE_NAMES = ["Short urban", "Dynamic urban", "Mixed suburban", "Highway"]


def make_models() -> dict:
    """Name -> (columns, model). The temperature line is a tougher baseline than the mean."""
    folds = KFold(5, shuffle=True, random_state=0)
    return {
        "Temperature line": (["ambient_temp"], make_pipeline(SimpleImputer(), LinearRegression())),
        "Lasso": (X_COLS, make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LassoCV(cv=folds, random_state=0))),
        "Random forest": (X_COLS, make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
            n_estimators=380, max_depth=12, min_samples_leaf=5, max_features=0.33, random_state=0, n_jobs=2))),
    }


def compare(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    y = test[TARGET].to_numpy()
    preds = {"Training mean": np.full(len(y), train[TARGET].mean())}
    for name, (cols, model) in make_models().items():
        preds[name] = model.fit(train[cols], train[TARGET]).predict(test[cols])
    out = {}
    for name, p in preds.items():
        row = {"mae": mae(y, p), "r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
        for base, key in [("Training mean", "vs_mean"), ("Temperature line", "vs_temperature")]:
            b = preds[base]
            gain = lambda i: 100 * (1 - np.abs(y[i] - p[i]).sum() / np.abs(y[i] - b[i]).sum())  # noqa: E731, B023
            row[key] = [float(gain(np.arange(len(y)))), *cluster_bootstrap(gain, np.arange(len(y)))]
        out[name] = row
    return out


def unseen_cars(table: pd.DataFrame) -> list[dict]:
    rows = []
    for car in sorted(table.vehicle_id.unique()):
        train, test = table[table.vehicle_id != car], table[table.vehicle_id == car]
        cols, model = make_models()["Lasso"]
        rows.append({"car": car, "trips": len(test), "mean_mae": mae(test[TARGET], train[TARGET].mean()),
                     "lasso_mae": mae(test[TARGET], model.fit(train[cols], train[TARGET]).predict(test[cols]))})
    return rows


def driving_styles(trips: pd.DataFrame) -> tuple[pd.Series, float, float]:
    """Four K-Means styles fitted on each car's earlier trips, named by speed, with silhouettes."""
    x = trips[STYLE_FEATURES].assign(duration_min=np.log1p(trips.duration_min))
    early = ~latest_share(trips.start_ts, trips.vehicle_id)
    z = StandardScaler().fit(x[early]).transform(x)
    label = KMeans(4, n_init=50, random_state=0).fit(z[early]).predict(z)
    order = trips.groupby(label).speed_mean_moving.median().sort_values().index
    style = pd.Series(label, index=trips.index).map(dict(zip(order, STYLE_NAMES)))
    bins = pd.cut(trips.speed_mean_moving, [0, 30, 60, np.inf], labels=False)
    return style, float(silhouette_score(z, label)), float(silhouette_score(z, bins))


def style_test(values: np.ndarray, style: np.ndarray, cars: np.ndarray, n_perm: int = 10_000) -> float:
    """Permutation p-value for a difference between style means, shuffling within each car."""
    codes, names = pd.factorize(style)

    def spread(c):
        return np.std(np.bincount(c, values) / np.bincount(c))

    rng = np.random.default_rng(0)
    seen = spread(codes)
    return (1 + sum(spread(shuffle_within(codes, cars, rng)) >= seen for _ in range(n_perm))) / (n_perm + 1)


def main():
    trips = pd.read_parquet(DATA / "trips.parquet")
    table = energy_table(pd.read_parquet(DATA / "driving_10s.parquet"), trips)
    held_out = latest_share(table.start_ts, table.vehicle_id)
    result = {"trips": len(table), "train_trips": int((~held_out).sum()), "test_trips": int(held_out.sum()),
              "models": compare(table[~held_out], table[held_out]), "unseen_cars": unseen_cars(table)}

    trips["style"], sil, sil_bins = driving_styles(trips)
    e = trips[trips.energy_valid & trips.ambient_temp_mean.notna()]
    bands = pd.cut(e.ambient_temp_mean, [-np.inf, 0, 20, np.inf], labels=["below_0", "0_to_20", "above_20"])
    slope, start = np.polyfit(e.ambient_temp_mean, e.soc_per_100km, 1)
    adjusted = e.soc_per_100km - (start + slope * e.ambient_temp_mean)
    result["temperature"] = {
        "trips": len(e), "rho_temperature": float(spearmanr(e.ambient_temp_mean, e.soc_per_100km)[0]),
        "rho_speed": float(spearmanr(e.speed_mean_moving, e.soc_per_100km)[0]),
        "median_by_band": e.groupby(bands, observed=True).soc_per_100km.median().to_dict()}
    result["styles"] = {
        "silhouette": sil, "silhouette_speed_bins": sil_bins, "trips_by_style": trips["style"].value_counts().to_dict(),
        "adjusted_mean": adjusted.groupby(e["style"]).mean().to_dict(),
        "p_raw": style_test(e.soc_per_100km.to_numpy(), e["style"].to_numpy(), e.vehicle_id.to_numpy()),
        "p_adjusted": style_test(adjusted.to_numpy(), e["style"].to_numpy(), e.vehicle_id.to_numpy())}
    (ROOT / "reports" / "energy_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
