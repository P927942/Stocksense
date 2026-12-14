"""Forecast scorecards from arrays. Used by the pipeline and by `stocksense.refresh`.

Two views of accuracy are reported:
  all days       forecast vs recorded sales on every test day
  in-stock days  excludes item-days flagged as probable empty shelves; there recorded sales
                 equal demand, which is what a demand forecast is meant to predict
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stocksense.evaluation import metrics as M

MODELS = ["naive", "ma28", "tsb", "lgbm"]


def _masked(a, f, mask):
    return (a[mask], f[mask]) if mask is not None else (a, f)


def forecast_tables(Y: np.ndarray, ev: dict[str, np.ndarray], instock: np.ndarray, meta: pd.DataFrame,
                    fest: np.ndarray, fold_of_day: np.ndarray, cutoff_labels: list[str], scale: np.ndarray,
                    quantiles: list[float], n_boot: int = 1000, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Y, ev[*], instock: (n, D) over the test window; fest, fold_of_day: (D,)."""
    meta = meta.reset_index(drop=True)
    overall, by_fold, seg = [], [], []
    for view, mask in [("all days", None), ("in-stock days", instock)]:
        for m in MODELS:
            a, f = _masked(Y, ev[m], mask)
            mase = M.mase(Y, ev[m], scale) if mask is None else M.mase(
                np.where(instock, Y, 0), np.where(instock, ev[m], 0), scale)
            overall.append({"view": view, "model": m, "WAPE": M.wape(a, f), "MASE": mase, "bias": M.bias(a, f),
                            "RMSE": float(np.sqrt(np.mean((f - a) ** 2)))})
        for i, lab in enumerate(cutoff_labels):
            s = fold_of_day == i
            for m in MODELS:
                a, f = _masked(Y[:, s], ev[m][:, s], None if mask is None else mask[:, s])
                by_fold.append({"view": view, "fold": i, "cutoff": lab, "model": m, "WAPE": M.wape(a, f),
                                "bias": M.bias(a, f)})
        for col in ["demand_class", "velocity", "cat_id"]:
            for val, grp in meta.groupby(col):
                rows = grp.index.to_numpy()
                for m in MODELS:
                    a, f = _masked(Y[rows], ev[m][rows], None if mask is None else mask[rows])
                    seg.append({"view": view, "segment": col, "value": val, "model": m, "series": len(rows),
                                "WAPE": M.wape(a, f), "bias": M.bias(a, f)})
        for val, s in [("festival days", fest), ("normal days", ~fest)]:
            for m in MODELS:
                a, f = _masked(Y[:, s], ev[m][:, s], None if mask is None else mask[:, s])
                seg.append({"view": view, "segment": "period", "value": val, "model": m, "series": int(s.sum()),
                            "WAPE": M.wape(a, f), "bias": M.bias(a, f)})
    overall = pd.DataFrame(overall)
    base = overall[overall["model"] == "naive"].set_index("view")["WAPE"]
    overall["WAPE_vs_naive_pct"] = 100 * (overall["WAPE"] / overall["view"].map(base) - 1)

    qrows = []
    for q in quantiles:
        k = f"p{int(q * 100)}"
        qrows.append({"quantile": q, "pinball_loss": M.pinball(Y, ev[k], q),
                      "share_strictly_below": float((Y < ev[k]).mean()),
                      "share_at_or_below": float((Y <= ev[k]).mean())})
    qtab = pd.DataFrame(qrows)
    lo, hi = f"p{int(min(quantiles) * 100)}", f"p{int(max(quantiles) * 100)}"
    interval = M.coverage(Y, ev[hi], ev[lo])

    rng = np.random.default_rng(seed)
    boot = []
    for view, mask in [("all days", np.ones_like(instock)), ("in-stock days", instock)]:
        a_s = (Y * mask).sum(axis=1)
        idx = rng.integers(0, len(a_s), size=(n_boot, len(a_s)))
        e_n = (np.abs(ev["naive"] - Y) * mask).sum(axis=1)
        for m in ["ma28", "tsb", "lgbm"]:
            e_m = (np.abs(ev[m] - Y) * mask).sum(axis=1)
            diff = (e_m[idx].sum(1) - e_n[idx].sum(1)) / a_s[idx].sum(1)
            boot.append({"view": view, "model": m, "WAPE_minus_naive": float((e_m.sum() - e_n.sum()) / a_s.sum()),
                         "ci_low": float(np.quantile(diff, 0.025)), "ci_high": float(np.quantile(diff, 0.975))})
        e_ma = (np.abs(ev["ma28"] - Y) * mask).sum(axis=1)
        e_l = (np.abs(ev["lgbm"] - Y) * mask).sum(axis=1)
        diff = (e_l[idx].sum(1) - e_ma[idx].sum(1)) / a_s[idx].sum(1)
        boot.append({"view": view, "model": "lgbm_vs_ma28", "WAPE_minus_naive": float((e_l.sum() - e_ma.sum()) / a_s.sum()),
                     "ci_low": float(np.quantile(diff, 0.025)), "ci_high": float(np.quantile(diff, 0.975))})

    return {"metrics_overall": overall, "metrics_by_fold": pd.DataFrame(by_fold),
            "metrics_segments": pd.DataFrame(seg), "quantile_metrics": qtab, "bootstrap": pd.DataFrame(boot),
            "_interval_coverage": interval}
