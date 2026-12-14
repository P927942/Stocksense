"""Leak-free feature matrices.

Rule: a feature for target day t may only use sales from day t - min_lag or earlier.
With min_lag = 14 one trained model serves every horizon from 1 to 14 days, so the same
model can be re-forecast weekly inside a test window without retraining.
Prices and calendar fields are known in advance (planned prices, public holidays).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stocksense.data.load import Panel
from stocksense.features.calendar import event_dates, festival_features

FEATURE_GROUPS = {
    "lags_rolling": [],     # filled in build_features
    "calendar": ["dow", "dom", "month", "weekofyear", "is_weekend"],
    "festival": ["event_type", "fest_days_to_next", "fest_next_intensity", "fest_days_since_last",
                 "fest_last_intensity", "fest_ramp", "fest_pre_window", "fest_today"],
    "price_promo": ["price", "price_rel_28", "price_rel_max", "price_chg_7", "snap"],
    "hierarchy": ["item_code", "dept_code", "cat_code", "store_code"],
}
CATEGORICAL = ["item_code", "dept_code", "cat_code", "store_code", "event_type", "dow"]


def _shift(M: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(M, np.nan, dtype=np.float32)
    if k < M.shape[1]:
        out[:, k:] = M[:, : M.shape[1] - k]
    return out


def _window_sum(C: np.ndarray, end_offset: int, w: int) -> np.ndarray:
    """Sum of the w values ending at column t - end_offset, from a prefix-sum matrix C (n, T+1)."""
    T = C.shape[1] - 1
    t = np.arange(T)
    b = t - end_offset + 1          # exclusive end
    a = b - w
    ok = a >= 0
    out = np.full((C.shape[0], T), np.nan, np.float32)
    out[:, ok] = C[:, b[ok]] - C[:, a[ok]]
    return out


@dataclass
class FeatureStore:
    matrix: dict[str, np.ndarray]     # (n, T)
    daily: pd.DataFrame               # (T, k)
    series: pd.DataFrame              # (n, k)
    groups: dict[str, list[str]]

    @property
    def columns(self) -> list[str]:
        return list(self.matrix) + list(self.daily.columns) + list(self.series.columns)

    def frame(self, t0: int, t1: int, rows: np.ndarray | None = None, drop: list[str] | None = None) -> pd.DataFrame:
        """Rows for days [t0, t1), series-major (series 0 days t0..t1-1, then series 1, ...)."""
        n = next(iter(self.matrix.values())).shape[0]
        rows = np.arange(n) if rows is None else rows
        L = t1 - t0
        drop = set(drop or [])
        cols = {}
        for k, M in self.matrix.items():
            if k not in drop:
                cols[k] = M[rows, t0:t1].ravel()
        for k in self.daily.columns:
            if k not in drop:
                cols[k] = np.tile(self.daily[k].to_numpy()[t0:t1], len(rows))
        for k in self.series.columns:
            if k not in drop:
                cols[k] = np.repeat(self.series[k].to_numpy()[rows], L)
        df = pd.DataFrame(cols)
        for c in CATEGORICAL:
            if c in df:
                df[c] = df[c].astype("int32")
        return df


def build_features(panel: Panel, cfg: dict) -> FeatureStore:
    fc = cfg["features"]
    min_lag = int(fc["min_lag"])
    Y = panel.sales.astype(np.float32)
    n, T = Y.shape

    m: dict[str, np.ndarray] = {}
    for k in fc["lags"]:
        assert k >= min_lag, "a lag shorter than min_lag would leak future data"
        m[f"lag_{k}"] = _shift(Y, k)
    same_dow = [k for k in (14, 21, 28, 35) if k >= min_lag]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m["dow_mean_4w"] = np.nanmean(np.stack([_shift(Y, k) for k in same_dow]), axis=0).astype(np.float32)

    C = np.zeros((n, T + 1), np.float64)
    C[:, 1:] = np.cumsum(Y, axis=1)
    C2 = np.zeros((n, T + 1), np.float64)
    C2[:, 1:] = np.cumsum(Y.astype(np.float64) ** 2, axis=1)
    Cnz = np.zeros((n, T + 1), np.float64)
    Cnz[:, 1:] = np.cumsum(Y > 0, axis=1)
    for w in fc["rolling_windows"]:
        m[f"rmean_{w}"] = _window_sum(C, min_lag, w) / w
    s28 = _window_sum(C, min_lag, 28)
    q28 = _window_sum(C2, min_lag, 28)
    m["rstd_28"] = np.sqrt(np.maximum(q28 / 28 - (s28 / 28) ** 2, 0)).astype(np.float32)
    m["zero_share_28"] = (1 - _window_sum(Cnz, min_lag, 28) / 28).astype(np.float32)
    w_short, w_long = min(fc["rolling_windows"]), max(fc["rolling_windows"])
    m["trend_short_long"] = (m[f"rmean_{w_short}"] / (m[f"rmean_{w_long}"] + 0.1)).astype(np.float32)

    # prices (planned, so same-day values are allowed)
    P = panel.price.astype(np.float32)
    Pdf = pd.DataFrame(P.T)
    m["price"] = P
    m["price_rel_28"] = (P / Pdf.rolling(28, min_periods=1).mean().to_numpy().T).astype(np.float32)
    m["price_rel_max"] = (P / np.fmax.accumulate(np.nan_to_num(P, nan=0.0), axis=1)).astype(np.float32)
    m["price_chg_7"] = (P / _shift(P, 7) - 1).astype(np.float32)
    state = panel.meta["state_id"].to_numpy()
    snap = np.zeros((n, T), np.float32)
    for s in np.unique(state):
        col = f"snap_{s}"
        if col in panel.calendar:
            snap[state == s] = panel.calendar[col].to_numpy(np.float32)
    m["snap"] = snap

    cal = panel.calendar
    daily = pd.DataFrame({
        "dow": panel.dates.dayofweek.to_numpy(),
        "dom": panel.dates.day.to_numpy(),
        "month": panel.dates.month.to_numpy(),
        "weekofyear": panel.dates.isocalendar().week.to_numpy().astype(int),
        "is_weekend": (panel.dates.dayofweek >= 5).astype(int),
        "event_type": pd.Categorical(cal["event_type_1"].fillna("none"),
                                     categories=["none", "Cultural", "National", "Religious", "Sporting"]).codes,
    })
    events = event_dates(cfg["calendar"], cal)
    fest = festival_features(panel.dates, events).reset_index(drop=True)
    daily = pd.concat([daily, fest], axis=1)

    meta = panel.meta
    series = pd.DataFrame({
        "item_code": pd.Categorical(meta["item_id"]).codes,
        "dept_code": pd.Categorical(meta["dept_id"]).codes,
        "cat_code": pd.Categorical(meta["cat_id"]).codes,
        "store_code": pd.Categorical(meta["store_id"]).codes,
    })

    groups = {k: list(v) for k, v in FEATURE_GROUPS.items()}
    groups["lags_rolling"] = [k for k in m if k.startswith(("lag_", "rmean_", "rstd_", "zero_share", "dow_mean", "trend_"))]
    return FeatureStore(matrix=m, daily=daily, series=series, groups=groups)
