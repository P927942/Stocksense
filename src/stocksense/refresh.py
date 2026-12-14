"""Re-score forecasts and re-run the inventory simulation from saved artefacts, without retraining.

Use it after changing configs/costs.yaml (lead time, cost assumptions, service levels):

    python -m stocksense.refresh            # ~1 minute instead of the ~45-minute full pipeline
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from stocksense.config import load_config
from stocksense.evaluation import metrics as M
from stocksense.evaluation.report import forecast_tables
from stocksense.inventory import policies as P
from stocksense.inventory.context import InventoryContext
from stocksense.run import SCALE_DAYS, inventory_tables, write_reports

log = logging.getLogger("stocksense")


def main(config: str = "configs/base.yaml") -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(config)
    out = cfg.path("outputs")
    old = json.loads((out / "summary.json").read_text())

    meta = pd.read_parquet(out / "meta.parquet")
    ids = meta["id"].tolist()
    sales = pd.read_parquet(out / "sales.parquet")
    dates = pd.DatetimeIndex(sorted(sales["date"].unique()))
    wide = lambda col: sales.pivot(index="id", columns="date", values=col).loc[ids].to_numpy()  # noqa: E731
    Y, price, stockout = wide("sales").astype(np.float64), wide("price").astype(np.float64), wide("stockout_flag").astype(bool)

    folds = pd.read_csv(out / "folds.csv")
    cutoffs = [int(dates.get_loc(pd.Timestamp(c))) for c in folds["cutoff"]]
    test_days = int((pd.Timestamp(folds["test_end"].iloc[0]) - pd.Timestamp(folds["test_start"].iloc[0])).days) + 1
    s0, s1 = cutoffs[0] + 1, len(dates)

    e = pd.read_parquet(out / "eval_forecasts.parquet")
    models = [c for c in e.columns if c not in ("id", "date", "fold", "h")]
    ev = {m: e.pivot(index="id", columns="date", values=m).loc[ids].to_numpy() for m in models}
    fold_of_day = e[e["id"] == ids[0]].sort_values("date")["fold"].to_numpy()

    fd = pd.read_csv(out / "festival_days.csv", parse_dates=["date"]).set_index("date")["festival_window"]
    fest = fd.reindex(dates[s0:s1]).fillna(False).to_numpy(bool)
    scale = M.seasonal_scale(Y[:, s0 - SCALE_DAYS: s0])
    tables = forecast_tables(Y[:, s0:s1], ev, ~stockout[:, s0:s1], meta, fest, fold_of_day,
                             folds["cutoff"].tolist(), scale, cfg["model"]["quantiles"],
                             cfg["backtest"]["bootstrap_samples"], cfg.get("seed", 42))
    for keep in ["metrics_horizon", "ablation"]:      # need the trained models; keep the pipeline's version
        tables[keep] = pd.read_csv(out / f"{keep}.csv")

    mu = pd.read_parquet(out / "lgbm_by_fold.parquet")
    mu_by_fold = {int(f): g.pivot(index="id", columns="offset", values="mu").loc[ids].to_numpy(np.float64)
                  for f, g in mu.groupby("fold")}
    F = np.full_like(Y, np.nan)
    F[:, s0:s1] = ev["lgbm"]
    costs = cfg["costs"]
    calib_folds = int((folds["role"] == "calibration").sum())
    cls = meta["demand_class"].to_numpy()
    calib = slice(s0, s0 + calib_folds * test_days)
    pooled = P.pooled_quantiles(Y, F, cls, calib, list(range(2, 15)),
                                sorted(set(costs["service_levels"]) | {costs["target_service_level"]}))
    pooled.to_csv(out / "pooled_quantiles.csv", index=False)
    ctx = InventoryContext(Y, price, F, mu_by_fold, cutoffs, s0, s1, calib_folds, test_days, cls, pooled)
    inv = inventory_tables(ctx, costs, meta)

    summary = write_reports(out, tables, inv, {k: old[k] for k in ("scope", "data_quality", "runtime_minutes")}
                            | {"costs": costs})
    log.info("refreshed. Headline: %s", json.dumps({k: v for k, v in summary["inventory"].items() if k != "by_policy"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    main(ap.parse_args().config)
