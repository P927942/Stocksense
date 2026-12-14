"""Order-up-to levels S for each replenishment policy.

At review day t a policy must cover demand over the protection interval W = L + R days
(lead time + review period). Every policy only uses information available before day t.

  naive_fixed_ss  seasonal-naive forecast + safety stock from the last 28 days' sales variability
  lgbm_normal     LightGBM mean + normal safety stock from past daily forecast errors (sigma * sqrt(W))
  lgbm_conformal  LightGBM mean + empirical quantile of past W-day cumulative errors (split-conformal),
                  shrunk towards the demand-class pooled quantile when an item has little history
  oracle          perfect foresight of the next W days' demand (lower bound on cost)
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

POLICIES = ["naive_fixed_ss", "lgbm_normal", "lgbm_conformal", "oracle"]
POLICY_LABELS = {
    "naive_fixed_ss": "Seasonal naive + fixed safety stock",
    "lgbm_normal": "LightGBM + normal safety stock",
    "lgbm_conformal": "LightGBM + calibrated quantile",
    "oracle": "Oracle (perfect foresight)",
}
SHRINK_K = 30.0


def z_value(alpha: float) -> float:
    return NormalDist().inv_cdf(alpha)


def review_days(start: int, end: int, R: int) -> list[int]:
    return list(range(start, end, R))


def review_forecasts(mu_by_fold: dict[int, np.ndarray], cutoffs: list[int], reviews: list[int], W: int) -> np.ndarray:
    """(n, n_reviews, W) LightGBM mean for days t..t+W-1, from the model of the fold containing t."""
    out = []
    for t in reviews:
        f = max(i for i, c in enumerate(cutoffs) if c < t)
        k = t - (cutoffs[f] + 1)
        mu = mu_by_fold[f][:, k:k + W]
        if mu.shape[1] < W:
            mu = np.pad(mu, ((0, 0), (0, W - mu.shape[1])), constant_values=np.nan)
        out.append(mu)
    return np.nan_to_num(np.stack(out, axis=1), nan=0.0)


def naive_levels(Y: np.ndarray, reviews: list[int], W: int, alpha: float) -> np.ndarray:
    z = z_value(alpha)
    S = []
    for t in reviews:
        f = np.stack([Y[:, t + k - 7 * int(np.ceil((k + 1) / 7))] for k in range(W)], axis=1)
        sigma = Y[:, t - 28:t].std(axis=1)
        S.append(f.sum(axis=1) + z * sigma * np.sqrt(W))
    return np.maximum(np.stack(S, axis=1), 0)


def normal_levels(mu_rev: np.ndarray, resid: np.ndarray, reviews: list[int], calib_start: int,
                  W: int, alpha: float) -> np.ndarray:
    """resid: (n, T) actual - forecast per day (NaN where no forecast existed)."""
    z = z_value(alpha)
    S = []
    for r, t in enumerate(reviews):
        e = resid[:, calib_start:t]
        sigma = np.sqrt(np.nanmean(e ** 2, axis=1))
        S.append(mu_rev[:, r].sum(axis=1) + z * sigma * np.sqrt(W))
    return np.maximum(np.stack(S, axis=1), 0)


def window_errors(Yc: np.ndarray, Fc: np.ndarray, W: int) -> tuple[np.ndarray, np.ndarray]:
    """W-day cumulative errors (actual - forecast) and forecast totals for every start day."""
    Ce = np.concatenate([np.zeros((Yc.shape[0], 1)), np.cumsum(Yc - Fc, axis=1)], axis=1)
    Cf = np.concatenate([np.zeros((Yc.shape[0], 1)), np.cumsum(Fc, axis=1)], axis=1)
    E = Ce[:, W:] - Ce[:, :-W]
    Fs = Cf[:, W:] - Cf[:, :-W]
    return E, Fs


def pooled_quantiles(Y: np.ndarray, F: np.ndarray, classes: np.ndarray, calib: slice,
                     Ws: list[int], alphas: list[float]) -> pd.DataFrame:
    """Demand-class pooled quantile of normalised W-day errors e = E / sqrt(F_sum + 1), from calibration days."""
    rows = []
    for W in Ws:
        E, Fs = window_errors(Y[:, calib], F[:, calib], W)
        e = E / np.sqrt(Fs + 1)
        for cls in np.unique(classes):
            v = e[classes == cls].ravel()
            for a in alphas:
                rows.append({"W": W, "demand_class": cls, "alpha": a, "q_norm": float(np.quantile(v, a))})
    return pd.DataFrame(rows)


def conformal_levels(mu_rev: np.ndarray, Y: np.ndarray, F: np.ndarray, reviews: list[int], calib_start: int,
                     W: int, alpha: float, classes: np.ndarray, pooled: pd.DataFrame) -> np.ndarray:
    """F: (n, T) the forecast that was live for each day (each day from its own fold's model)."""
    pq = pooled[(pooled["W"] == W) & np.isclose(pooled["alpha"], alpha)].set_index("demand_class")["q_norm"]
    q_pool_norm = pd.Series(classes).map(pq).fillna(pq.mean()).to_numpy()
    S = []
    for r, t in enumerate(reviews):
        mu_sum = mu_rev[:, r].sum(axis=1)
        E, _ = window_errors(Y[:, calib_start:t], F[:, calib_start:t], W)
        n_w = E.shape[1]
        q_series = np.quantile(E, alpha, axis=1) if n_w > 0 else np.zeros(Y.shape[0])
        q_pool = q_pool_norm * np.sqrt(mu_sum + 1)
        q = (n_w * q_series + SHRINK_K * q_pool) / (n_w + SHRINK_K)
        S.append(mu_sum + q)
    return np.maximum(np.stack(S, axis=1), 0)


def oracle_levels(Y: np.ndarray, reviews: list[int], W: int) -> np.ndarray:
    return np.stack([Y[:, t:t + W].sum(axis=1) for t in reviews], axis=1)
