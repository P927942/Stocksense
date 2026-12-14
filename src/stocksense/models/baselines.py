"""Simple forecasts every model must beat. All work on the wide sales matrix Y (n, T).

`origin` is the first day being forecast; only Y[:, :origin] may be used.
Each function returns an (n, H) array for horizons 1..H.
"""

from __future__ import annotations

import numpy as np


def seasonal_naive(Y: np.ndarray, origin: int, H: int) -> np.ndarray:
    """Same weekday in the most recent observed week (repeated for horizons beyond 7)."""
    out = np.empty((Y.shape[0], H), np.float32)
    for h in range(1, H + 1):
        d = origin + h - 1
        back = 7 * int(np.ceil(h / 7))
        out[:, h - 1] = Y[:, d - back]
    return out


def moving_average(Y: np.ndarray, origin: int, H: int, window: int = 28) -> np.ndarray:
    m = Y[:, origin - window: origin].mean(axis=1)
    return np.repeat(m[:, None], H, axis=1).astype(np.float32)


def tsb_states(Y: np.ndarray, origins: list[int], start: int = 0, alpha_d: float = 0.1,
               alpha_p: float = 0.1) -> dict[int, np.ndarray]:
    """Teunter-Syntetos-Babai method for intermittent demand, run once through time.

    Tracks the probability of a sale (p) and the size of a sale (z) separately; the forecast
    is p * z, flat across horizons. Returns the forecast level at each requested origin,
    using data strictly before that origin.
    """
    init = Y[:, start: start + 28]
    p = (init > 0).mean(axis=1).astype(np.float64)
    nz = (init > 0).sum(axis=1)
    z = np.where(nz > 0, init.sum(axis=1) / np.maximum(nz, 1), 1.0)
    wanted = set(origins)
    out = {}
    for t in range(start + 28, max(origins) + 1):
        if t in wanted:
            out[t] = (p * z).astype(np.float32)
        if t >= Y.shape[1]:
            break
        y = Y[:, t]
        pos = y > 0
        p = p + alpha_p * (pos.astype(np.float64) - p)
        z = np.where(pos, z + alpha_d * (y - z), z)
    return out
