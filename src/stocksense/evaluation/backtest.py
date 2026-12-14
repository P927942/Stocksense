"""Rolling-origin backtest.

Folds: each cutoff c is the last training day; the model is retrained on [c-train_days+1, c]
and scored on the next test_days. Inside a test window, forecasts are issued weekly (origins
c+1, c+8, c+15, c+22) for horizons 1..14, the way a replenishment team would use them.
Headline metrics score each test day once, from its own weekly origin (horizons 1..7).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from stocksense.data.load import Panel
from stocksense.features.build import FeatureStore
from stocksense.models import baselines, lgbm

log = logging.getLogger("stocksense")

MODELS = ["naive", "ma28", "tsb", "lgbm"]


@dataclass
class BacktestResult:
    cutoffs: list[int]                      # day index of each fold's last training day
    test_start: int
    test_end: int                           # exclusive
    eval: dict[str, np.ndarray]             # model -> (n, test_days_total) forecast, plus "p10".. quantiles
    fold_of_day: np.ndarray                 # fold index for each eval day
    h_of_day: np.ndarray                    # horizon (1..7) of each eval day from its weekly origin
    mu_by_fold: dict[int, np.ndarray]       # fold -> (n, predict_days) Tweedie mean from that fold's model
    horizon_errors: pd.DataFrame            # model, h, abs_error, actual (for the horizon chart)
    ablation: list[dict] = field(default_factory=list)
    shap_global: pd.DataFrame | None = None
    festival_lift: pd.DataFrame | None = None
    timings: dict = field(default_factory=dict)


def _train_rows(panel: Panel, c: int, train_days: int) -> tuple[int, int, np.ndarray]:
    t0, t1 = c - train_days + 1, c + 1
    w = (panel.active[:, t0:t1] & ~panel.stockout[:, t0:t1]).ravel()
    return t0, t1, w


def run_backtest(panel: Panel, fs: FeatureStore, cfg: dict) -> BacktestResult:
    bt, mc = cfg["backtest"], cfg["model"]
    seed = cfg.get("seed", 42)
    Y = panel.sales
    n, T = Y.shape
    cutoffs = [panel.day(c) for c in bt["cutoffs"]]
    test_days, R, H, P = bt["test_days"], bt["review_every"], bt["max_horizon"], bt["predict_days"]
    for a, b in zip(cutoffs, cutoffs[1:]):
        assert b - a == test_days, "folds must be contiguous"
    test_start, test_end = cutoffs[0] + 1, cutoffs[-1] + 1 + test_days
    assert test_end <= T
    D = test_end - test_start

    origins = [c + 1 + R * k for c in cutoffs for k in range(test_days // R)]
    tsb = baselines.tsb_states(Y, origins)

    ev = {m: np.full((n, D), np.nan, np.float32) for m in MODELS + [f"p{int(q*100)}" for q in mc["quantiles"]]}
    fold_of_day = np.repeat(np.arange(len(cutoffs)), test_days)
    h_of_day = np.tile(np.arange(1, R + 1), D // R)

    # ---- baselines, weekly origins, horizons 1..H
    hz_rows = []
    for o in origins:
        fc = {
            "naive": baselines.seasonal_naive(Y, o, H),
            "ma28": baselines.moving_average(Y, o, H, 28),
            "tsb": np.repeat(tsb[o][:, None], H, axis=1),
        }
        j = o - test_start
        for m, F in fc.items():
            ev[m][:, j:j + R] = F[:, :R]
            for h in range(1, H + 1):
                d = o + h - 1
                if d < test_end:
                    hz_rows.append((m, h, float(np.abs(F[:, h - 1] - Y[:, d]).sum()), float(Y[:, d].sum())))

    # ---- LightGBM per fold
    mu_by_fold, timings, ablation = {}, {}, []
    lift_parts = []
    shap_global = None
    abl_folds = {panel.day(c) for c in mc.get("ablation_folds", [])}
    for f, c in enumerate(cutoffs):
        t_start = time.time()
        t0, t1, w = _train_rows(panel, c, bt["train_days"])
        X = fs.frame(t0, t1)[w]
        y = Y[:, t0:t1].ravel()[w]
        point = lgbm.train_point(X, y, mc["point_params"], mc["point_rounds"], seed)

        p1 = min(c + 1 + P, T)
        Xp = fs.frame(c + 1, p1)
        mu = np.full((n, P), np.nan, np.float32)
        mu[:, : p1 - c - 1] = lgbm.predict(point, Xp).reshape(n, -1)
        mu_by_fold[f] = mu
        j = c + 1 - test_start
        ev["lgbm"][:, j:j + test_days] = mu[:, :test_days]

        Xt = fs.frame(c + 1, c + 1 + test_days)
        qs = []
        for q in mc["quantiles"]:
            qm = lgbm.train_quantile(X, y, q, mc["quantile_params"], mc["quantile_rounds"], seed)
            qs.append(lgbm.predict(qm, Xt).reshape(n, -1))
        qs = np.sort(np.stack(qs), axis=0)          # no quantile crossing
        for q, arr in zip(mc["quantiles"], qs):
            ev[f"p{int(q*100)}"][:, j:j + test_days] = arr

        # festival lift: SHAP of the festival group on the first two (holiday) folds
        if f < 2:
            contrib = lgbm.contributions(point, Xt)
            fest_cols = [col for col in fs.groups["festival"] if col in contrib]
            fc_sum = contrib[fest_cols].sum(axis=1).to_numpy().reshape(n, -1)
            pred = mu[:, :test_days]
            lift_parts.append(pd.DataFrame({
                "date": panel.dates[c + 1: c + 1 + test_days],
                "fold": f,
                "festival_shap_mean": fc_sum.mean(axis=0),
                "forecast_units": pred.sum(axis=0),
                "actual_units": Y[:, c + 1: c + 1 + test_days].sum(axis=0),
            }))

        if f == len(cutoffs) - 1:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X), size=min(mc["shap_sample_rows"], len(X)), replace=False)
            contrib = lgbm.contributions(point, X.iloc[idx])
            imp = contrib.drop(columns="bias").abs().mean().sort_values(ascending=False)
            grp = {col: g for g, cols in fs.groups.items() for col in cols}
            shap_global = pd.DataFrame({"feature": imp.index, "mean_abs_shap": imp.values,
                                        "group": [grp.get(c_, "other") for c_ in imp.index]})

        if c in abl_folds:
            for g in mc["ablation_groups"]:
                drop = fs.groups[g]
                Xd = X.drop(columns=[col for col in drop if col in X.columns])
                m_abl = lgbm.train_point(Xd, y, mc["point_params"], mc["point_rounds"], seed)
                pa = lgbm.predict(m_abl, fs.frame(c + 1, c + 1 + test_days, drop=drop)).reshape(n, -1)
                ablation.append({"fold": f, "group_removed": g, "pred": pa, "base": mu[:, :test_days].copy(),
                                 "actual": Y[:, c + 1: c + 1 + test_days].copy(), "start": c + 1})
        timings[f] = round(time.time() - t_start, 1)
        log.info("fold %d (cutoff %s) done in %.0fs", f, panel.dates[c].date(), timings[f])

    # LightGBM "horizon": error by days since the model's information cut-off
    for f, c in enumerate(cutoffs):
        mu = mu_by_fold[f]
        for k in range(test_days):
            d = c + 1 + k
            hz_rows.append(("lgbm_by_model_age", k + 1, float(np.abs(mu[:, k] - Y[:, d]).sum()), float(Y[:, d].sum())))
    horizon = pd.DataFrame(hz_rows, columns=["model", "h", "abs_error", "actual"])

    return BacktestResult(cutoffs=cutoffs, test_start=test_start, test_end=test_end, eval=ev,
                          fold_of_day=fold_of_day, h_of_day=h_of_day, mu_by_fold=mu_by_fold,
                          horizon_errors=horizon, ablation=ablation, shap_global=shap_global,
                          festival_lift=pd.concat(lift_parts) if lift_parts else None, timings=timings)
