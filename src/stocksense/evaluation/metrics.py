"""Forecast accuracy metrics that behave well on intermittent retail data."""

from __future__ import annotations

import numpy as np


def wape(actual, forecast) -> float:
    """Weighted absolute % error: total absolute error / total demand. Defined at zero demand days."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.abs(f - a).sum() / max(a.sum(), 1e-9))


def bias(actual, forecast) -> float:
    """Signed: +0.05 means 5% over-forecast in total; negative bias causes stockouts."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float((f.sum() - a.sum()) / max(a.sum(), 1e-9))


def mase(actual_by_series: np.ndarray, forecast_by_series: np.ndarray, scale: np.ndarray) -> float:
    """Mean over series of MAE / in-sample seasonal-naive MAE. Below 1 beats seasonal naive."""
    mae = np.abs(forecast_by_series - actual_by_series).mean(axis=1)
    ok = scale > 0
    return float(np.mean(mae[ok] / scale[ok]))


def seasonal_scale(Y_train: np.ndarray, season: int = 7) -> np.ndarray:
    return np.abs(Y_train[:, season:] - Y_train[:, :-season]).mean(axis=1)


def pinball(actual, q_forecast, q: float) -> float:
    a, f = np.asarray(actual, float), np.asarray(q_forecast, float)
    d = a - f
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def coverage(actual, upper, lower=None) -> float:
    a = np.asarray(actual, float)
    ok = a <= np.asarray(upper, float)
    if lower is not None:
        ok &= a >= np.asarray(lower, float)
    return float(ok.mean())
