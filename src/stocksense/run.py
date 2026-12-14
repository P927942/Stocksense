"""End-to-end pipeline: data -> features -> backtest -> inventory simulation -> app artefacts.

    python -m stocksense.run --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stocksense.config import load_config
from stocksense.data.load import filled_price, load_panel
from stocksense.data.quality import classify_demand, flag_stockouts, validate_panel
from stocksense.evaluation import metrics as M
from stocksense.evaluation.backtest import run_backtest
from stocksense.evaluation.report import forecast_tables
from stocksense.features.build import build_features
from stocksense.features.calendar import event_dates, festival_day_mask
from stocksense.inventory import policies as P
from stocksense.inventory.context import InventoryContext

log = logging.getLogger("stocksense")
SCALE_DAYS = 112  # history used for the MASE scale (also available to `stocksense.refresh`)


# ----------------------------------------------------------------------------- evaluation tables
def evaluation_tables(panel, bt, classes, fest_mask, cfg) -> dict[str, pd.DataFrame]:
    s0, s1 = bt.test_start, bt.test_end
    Y = panel.sales[:, s0:s1]
    meta = panel.meta.merge(classes, on="id")
    scale = M.seasonal_scale(panel.sales[:, s0 - SCALE_DAYS: s0])
    tables = forecast_tables(Y, bt.eval, ~panel.stockout[:, s0:s1], meta, fest_mask[s0:s1], bt.fold_of_day,
                             [str(panel.dates[c].date()) for c in bt.cutoffs], scale, cfg["model"]["quantiles"],
                             cfg["backtest"]["bootstrap_samples"], cfg.get("seed", 42))

    hz = bt.horizon_errors.groupby(["model", "h"], as_index=False)[["abs_error", "actual"]].sum()
    hz["WAPE"] = hz["abs_error"] / hz["actual"]
    tables["metrics_horizon"] = hz

    fm = fest_mask[s0:s1]
    abl = []
    for a in bt.ablation:
        sl = slice(a["start"] - s0, a["start"] - s0 + a["actual"].shape[1])
        fmask = fm[sl]
        abl.append({"fold": a["fold"], "cutoff": str(panel.dates[bt.cutoffs[a["fold"]]].date()),
                    "group_removed": a["group_removed"],
                    "WAPE_full": M.wape(a["actual"], a["base"]), "WAPE_without": M.wape(a["actual"], a["pred"]),
                    "festival_WAPE_full": M.wape(a["actual"][:, fmask], a["base"][:, fmask]) if fmask.any() else np.nan,
                    "festival_WAPE_without": M.wape(a["actual"][:, fmask], a["pred"][:, fmask]) if fmask.any() else np.nan})
    abl = pd.DataFrame(abl)
    if len(abl):
        abl["WAPE_change_pct"] = 100 * (abl["WAPE_without"] / abl["WAPE_full"] - 1)
        abl["festival_WAPE_change_pct"] = 100 * (abl["festival_WAPE_without"] / abl["festival_WAPE_full"] - 1)
    tables["ablation"] = abl
    return tables


# ----------------------------------------------------------------------------- inventory
def inventory_tables(ctx: InventoryContext, costs: dict, meta: pd.DataFrame) -> dict:
    alphas, target = costs["service_levels"], costs["target_service_level"]
    frontier = []
    for pol in ["naive_fixed_ss", "lgbm_normal", "lgbm_conformal"]:
        for a in alphas:
            r = ctx.run(pol, a, costs)
            frontier.append({"policy": pol, "alpha": a, **r.as_dict()})
    orc = ctx.run("oracle", target, costs)
    frontier.append({"policy": "oracle", "alpha": np.nan, **orc.as_dict()})
    frontier = pd.DataFrame(frontier)

    at = frontier[np.isclose(frontier["alpha"].fillna(-1), target) | (frontier["policy"] == "oracle")].copy()
    naive_cost = at.set_index("policy").loc["naive_fixed_ss", "total_cost"]
    at["cost_vs_naive_pct"] = 100 * (at["total_cost"] / naive_cost - 1)

    # equal achieved fill rate: interpolate the naive frontier at each LightGBM policy's fill rate
    nv = frontier[frontier["policy"] == "naive_fixed_ss"].sort_values("fill_rate")
    same_fill = {}
    for pol in ["lgbm_normal", "lgbm_conformal"]:
        r = at.set_index("policy").loc[pol]
        c_n = float(np.interp(r["fill_rate"], nv["fill_rate"], nv["total_cost"]))
        i_n = float(np.interp(r["fill_rate"], nv["fill_rate"], nv["avg_inventory_value"]))
        same_fill[pol] = {"cost_saving_same_fill_pct": 100 * (1 - r["total_cost"] / c_n),
                          "inventory_value_saving_same_fill_pct": 100 * (1 - r["avg_inventory_value"] / i_n),
                          "cost_saving_same_target_pct": float(-r["cost_vs_naive_pct"]), "fill_rate": float(r["fill_rate"]),
                          "oracle_gap_closed_pct": 100 * (naive_cost - r["total_cost"]) / max(naive_cost - orc.total_cost, 1e-9)}
    best = min(same_fill, key=lambda p: at.set_index("policy").loc[p, "total_cost"])

    by_cat = []
    for cat, grp in meta.groupby("cat_id"):
        rows = grp.index.to_numpy()
        for pol in P.POLICIES:
            r = ctx.run(pol, target, costs, rows=rows)
            by_cat.append({"cat_id": cat, "policy": pol, **r.as_dict()})

    lt = []
    for L in costs["sensitivity"]["lead_times"]:
        for pol in ["naive_fixed_ss", "lgbm_normal", "lgbm_conformal"]:
            r = ctx.run(pol, target, costs, L=L)
            lt.append({"lead_time": L, "policy": pol, **r.as_dict()})
    sc = []
    for pct in costs["sensitivity"]["stockout_cost_pcts"]:
        for pol in ["naive_fixed_ss", "lgbm_normal", "lgbm_conformal"]:
            r = ctx.run(pol, target, costs, stockout_pct=pct)
            sc.append({"stockout_cost_pct": pct, "policy": pol, **r.as_dict()})

    headline = {
        "target_service_level": target,
        "best_policy": best,
        "cost_saving_vs_naive_same_fill_pct": same_fill[best]["cost_saving_same_fill_pct"],
        "cost_saving_vs_naive_same_target_pct": same_fill[best]["cost_saving_same_target_pct"],
        "inventory_value_saving_same_fill_pct": same_fill[best]["inventory_value_saving_same_fill_pct"],
        "best_fill_rate": same_fill[best]["fill_rate"],
        "naive_fill_rate": float(at.set_index("policy").loc["naive_fixed_ss", "fill_rate"]),
        "oracle_cost_gap_closed_pct": same_fill[best]["oracle_gap_closed_pct"],
        "by_policy": same_fill,
    }
    return {"policy_frontier": frontier, "policy_results": at, "policy_by_category": pd.DataFrame(by_cat),
            "sensitivity_lead_time": pd.DataFrame(lt), "sensitivity_stockout_cost": pd.DataFrame(sc), "headline": headline}


# ----------------------------------------------------------------------------- main
def main(config: str = "configs/base.yaml") -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    t_all = time.time()
    cfg = load_config(config)
    out = cfg.path("outputs")
    out.mkdir(parents=True, exist_ok=True)

    log.info("loading data")
    panel = load_panel(cfg)
    sm = cfg["stockout_mask"]
    panel.stockout = flag_stockouts(panel, sm["min_run"], sm["poisson_threshold"])
    quality = validate_panel(panel)
    log.info("validated: %d series x %d days", panel.n, panel.T)

    fs = build_features(panel, cfg)
    bt_cfg = cfg["backtest"]
    first_cut = panel.day(bt_cfg["cutoffs"][0])
    dc = cfg["demand_classes"]
    classes = classify_demand(panel, first_cut + 1, 365, dc["adi_cut"], dc["cv2_cut"])
    events = event_dates(cfg["calendar"], panel.calendar)
    fest_mask = festival_day_mask(panel.dates, events)

    log.info("backtest: %d folds", len(bt_cfg["cutoffs"]))
    bt = run_backtest(panel, fs, cfg)
    tables = evaluation_tables(panel, bt, classes, fest_mask, cfg)

    log.info("inventory simulation")
    costs = cfg["costs"]
    price = filled_price(panel)
    F = np.full(panel.sales.shape, np.nan, np.float32)
    F[:, bt.test_start:bt.test_end] = bt.eval["lgbm"]
    calib = slice(bt.test_start, bt.test_start + bt_cfg["calibration_folds"] * bt_cfg["test_days"])
    cls_arr = classes["demand_class"].to_numpy()
    pooled = P.pooled_quantiles(panel.sales, F, cls_arr, calib, list(range(2, 15)),
                                sorted(set(costs["service_levels"]) | {costs["target_service_level"]}))
    ctx = InventoryContext(panel.sales, price, F, bt.mu_by_fold, bt.cutoffs, bt.test_start, bt.test_end,
                           bt_cfg["calibration_folds"], bt_cfg["test_days"], cls_arr, pooled)
    inv = inventory_tables(ctx, costs, panel.meta)

    log.info("writing artefacts to %s", out)
    save_artifacts(out, panel, price, bt, classes, tables, inv, pooled, quality, events, fest_mask, cfg,
                   time.time() - t_all)
    log.info("done in %.1f min. Headline: %s", (time.time() - t_all) / 60, json.dumps(inv["headline"]))


def save_artifacts(out: Path, panel, price, bt, classes, tables, inv, pooled, quality, events, fest_mask, cfg, secs):
    ids = panel.meta["id"].to_numpy()
    meta = panel.meta.merge(classes, on="id")
    meta.to_parquet(out / "meta.parquet", index=False)

    h0 = bt.test_start - 112
    D = bt.test_end - h0
    pd.DataFrame({
        "id": np.repeat(ids, D),
        "date": np.tile(panel.dates[h0:bt.test_end].values, len(ids)),
        "sales": panel.sales[:, h0:bt.test_end].ravel(),
        "price": price[:, h0:bt.test_end].ravel(),
        "stockout_flag": panel.stockout[:, h0:bt.test_end].ravel(),
    }).to_parquet(out / "sales.parquet", index=False)

    De = bt.test_end - bt.test_start
    evdf = pd.DataFrame({"id": np.repeat(ids, De), "date": np.tile(panel.dates[bt.test_start:bt.test_end].values, len(ids)),
                         "fold": np.tile(bt.fold_of_day, len(ids)).astype("int8"),
                         "h": np.tile(bt.h_of_day, len(ids)).astype("int8")})
    for k, v in bt.eval.items():
        evdf[k] = v.ravel()
    evdf.to_parquet(out / "eval_forecasts.parquet", index=False)

    Pd = next(iter(bt.mu_by_fold.values())).shape[1]
    pd.concat([pd.DataFrame({"fold": np.int8(f), "id": np.repeat(ids, Pd), "offset": np.tile(np.arange(Pd, dtype=np.int16), len(ids)),
                             "mu": mu.ravel()}) for f, mu in bt.mu_by_fold.items()]).to_parquet(out / "lgbm_by_fold.parquet", index=False)

    folds = pd.DataFrame({"fold": range(len(bt.cutoffs)),
                          "cutoff": [str(panel.dates[c].date()) for c in bt.cutoffs],
                          "train_start": [str(panel.dates[c - cfg["backtest"]["train_days"] + 1].date()) for c in bt.cutoffs],
                          "test_start": [str(panel.dates[c + 1].date()) for c in bt.cutoffs],
                          "test_end": [str(panel.dates[c + cfg["backtest"]["test_days"]].date()) for c in bt.cutoffs],
                          "role": ["calibration" if i < cfg["backtest"]["calibration_folds"] else "simulation"
                                   for i in range(len(bt.cutoffs))],
                          "train_seconds": [bt.timings[i] for i in range(len(bt.cutoffs))]})
    folds.to_csv(out / "folds.csv", index=False)

    if bt.shap_global is not None:
        bt.shap_global.to_csv(out / "shap_importance.csv", index=False)
    if bt.festival_lift is not None:
        bt.festival_lift.to_csv(out / "festival_lift.csv", index=False)
    pooled.to_csv(out / "pooled_quantiles.csv", index=False)
    pd.DataFrame(events).assign(date=lambda d: d["date"].dt.date.astype(str)).to_csv(out / "events.csv", index=False)
    pd.DataFrame({"date": panel.dates.date.astype(str), "festival_window": fest_mask}).to_csv(out / "festival_days.csv", index=False)

    scope = {"stores": cfg["scope"]["stores"], "series": int(panel.n), "history_start": cfg["scope"]["history_start"],
             "test_start": str(panel.dates[bt.test_start].date()), "test_end": str(panel.dates[bt.test_end - 1].date()),
             "folds": len(bt.cutoffs)}
    summary = write_reports(out, tables, inv, {"scope": scope, "data_quality": quality, "costs": cfg["costs"],
                                               "runtime_minutes": round(secs / 60, 1)})
    try:  # optional experiment tracking
        import mlflow
        mlflow.set_experiment("stocksense")
        with mlflow.start_run():
            mlflow.log_params({"stores": str(cfg["scope"]["stores"]), "min_lag": cfg["features"]["min_lag"],
                               **{f"lgb_{k}": v for k, v in cfg["model"]["point_params"].items()}})
            mlflow.log_metrics({k: v for k, v in summary["forecast"].items() if isinstance(v, float)})
    except ImportError:
        pass


def write_reports(out: Path, tables: dict, inv: dict, base: dict) -> dict:
    """Write scorecards, simulation tables and summary.json (shared with `stocksense.refresh`)."""
    for name, df in tables.items():
        if not name.startswith("_"):
            df.to_csv(out / f"{name}.csv", index=False)
    for name in ["policy_frontier", "policy_results", "policy_by_category", "sensitivity_lead_time", "sensitivity_stockout_cost"]:
        inv[name].to_csv(out / f"{name}.csv", index=False)
    ov = tables["metrics_overall"].set_index(["view", "model"])
    fc = {}
    for view, key in [("all days", "all"), ("in-stock days", "instock")]:
        fc[key] = {m: {"WAPE": float(ov.loc[(view, m), "WAPE"]), "MASE": float(ov.loc[(view, m), "MASE"]),
                       "bias": float(ov.loc[(view, m), "bias"]),
                       "WAPE_vs_naive_pct": float(ov.loc[(view, m), "WAPE_vs_naive_pct"])}
                   for m in ov.loc[view].index}
    fc["interval_80_coverage"] = float(tables["_interval_coverage"])
    summary = dict(base, forecast=fc, inventory=inv["headline"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    main(ap.parse_args().config)
