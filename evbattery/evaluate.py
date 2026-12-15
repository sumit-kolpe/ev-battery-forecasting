"""Splits, metrics and resampling used by every experiment."""

import numpy as np
import pandas as pd


def latest_share(times: pd.Series, cars: pd.Series, share: float = 0.2) -> np.ndarray:
    """True for each car's most recent rows. Pass trip start times to keep whole trips together."""
    return (times.groupby(cars).rank(pct=True, method="max") > 1 - share).to_numpy()


def trip_start(table: pd.DataFrame) -> pd.Series:
    return table.groupby("trip_id").ts.transform("min")


def mae(y, pred) -> float:
    return float(np.abs(np.asarray(y) - np.asarray(pred)).mean())


def cluster_bootstrap(statistic, groups, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of statistic(row_indices), resampling whole groups such as trips."""
    codes, names = pd.factorize(np.asarray(groups))
    order = np.argsort(codes, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    draws = [statistic(np.concatenate([members[k] for k in rng.integers(0, len(names), len(names))]))
             for _ in range(n_boot)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(low), float(high)


def shuffle_within(values: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute values only between rows of the same group."""
    out = values.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        out[idx] = rng.permutation(values[idx])
    return out
