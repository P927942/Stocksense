"""Data validation, demand classification (ADI / CV^2) and stockout masking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stocksense.data.load import Panel


class DataValidationError(ValueError):
    pass


def validate_panel(panel: Panel) -> dict:
    """Hard checks raise; soft facts go into the data-quality report."""
    checks = {
        "dates_contiguous": bool((np.diff(panel.dates.values) == np.timedelta64(1, "D")).all()),
        "no_negative_sales": bool((panel.sales >= 0).all()),
        "sales_finite": bool(np.isfinite(panel.sales).all()),
        "ids_unique": bool(panel.meta["id"].is_unique),
        "prices_positive": bool((panel.price[np.isfinite(panel.price)] > 0).all()),
        "calendar_aligned": bool(len(panel.calendar) == panel.T),
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise DataValidationError(f"Data validation failed: {failed}")

    active = panel.active
    report = {
        "checks": checks,
        "n_series": int(panel.n),
        "n_days": int(panel.T),
        "first_date": str(panel.dates[0].date()),
        "last_date": str(panel.dates[-1].date()),
        "total_units": float(panel.sales.sum()),
        "inactive_cells_removed_pct": float(100 * (1 - active.mean())),
        "zero_sales_pct_active": float(100 * (panel.sales[active] == 0).mean()),
        "missing_price_pct_active": float(100 * (~np.isfinite(panel.price[active])).mean()),
        "series_never_sold": int((~active.any(axis=1)).sum()),
    }
    if panel.stockout is not None:
        report["probable_stockout_cells_pct_active"] = float(100 * panel.stockout[active].mean())
    return report


def flag_stockouts(panel: Panel, min_run: int = 7, threshold: float = 7.0) -> np.ndarray:
    """Flag zero-sale runs too long to be chance for the item's usual selling rate.

    Under a Poisson model with daily rate m, a run of L zero days has probability exp(-m*L).
    A run is flagged when m * L > threshold (probability below ~0.1%) and L >= min_run.
    The rate m is the item's mean over its active days, a deliberately simple, robust choice.
    """
    Y, active = panel.sales, panel.active
    n, T = Y.shape
    rate = np.where(active.any(axis=1), (Y * active).sum(axis=1) / np.maximum(active.sum(axis=1), 1), 0.0)
    flags = np.zeros_like(active)
    zero = (Y == 0) & active
    for i in range(n):
        z = zero[i]
        if not z.any() or rate[i] <= 0:
            continue
        # run-length encode the zero mask
        edges = np.diff(np.concatenate(([0], z.view(np.int8), [0])))
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        for s, e in zip(starts, ends):
            L = e - s
            if L >= min_run and rate[i] * L > threshold:
                flags[i, s:e] = True
    return flags


def classify_demand(panel: Panel, end_day: int, window: int = 365,
                    adi_cut: float = 1.32, cv2_cut: float = 0.49) -> pd.DataFrame:
    """Syntetos-Boylan classes from the `window` days before `end_day` (no test data used)."""
    s = slice(max(0, end_day - window), end_day)
    Y, A = panel.sales[:, s], panel.active[:, s]
    n_days = A.sum(axis=1)
    nz = (Y > 0) & A
    n_nz = nz.sum(axis=1)
    adi = np.where(n_nz > 0, n_days / np.maximum(n_nz, 1), np.inf)
    sizes_mean = np.where(n_nz > 0, (Y * nz).sum(axis=1) / np.maximum(n_nz, 1), 0)
    sizes_var = np.where(n_nz > 1, ((Y - sizes_mean[:, None]) ** 2 * nz).sum(axis=1) / np.maximum(n_nz - 1, 1), 0)
    cv2 = np.where(sizes_mean > 0, sizes_var / np.maximum(sizes_mean, 1e-9) ** 2, 0)
    cls = np.select(
        [(adi < adi_cut) & (cv2 < cv2_cut), (adi < adi_cut) & (cv2 >= cv2_cut), (adi >= adi_cut) & (cv2 < cv2_cut)],
        ["smooth", "erratic", "intermittent"], default="lumpy")
    mean_rate = (Y * A).sum(axis=1) / np.maximum(n_days, 1)
    q50, q80 = np.quantile(mean_rate, [0.5, 0.8])
    velocity = np.select([mean_rate >= q80, mean_rate >= q50], ["fast", "medium"], default="slow")
    return pd.DataFrame({"id": panel.meta["id"].values, "adi": adi, "cv2": cv2,
                         "demand_class": cls, "velocity": velocity, "mean_daily_sales": mean_rate})
