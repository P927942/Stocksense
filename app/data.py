"""Cached access to the pipeline artefacts in app_data/ (produced by `python -m stocksense.run`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import os  # noqa: E402

from stocksense.inventory.context import InventoryContext  # noqa: E402

APP_DATA = Path(os.environ.get("STOCKSENSE_APP_DATA", ROOT / "app_data"))


@st.cache_data
def summary() -> dict:
    return json.loads((APP_DATA / "summary.json").read_text())


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(APP_DATA / f"{name}.csv")


@st.cache_data
def costs() -> dict:
    return yaml.safe_load((ROOT / "configs" / "costs.yaml").read_text())


@st.cache_data
def meta() -> pd.DataFrame:
    m = pd.read_parquet(APP_DATA / "meta.parquet")
    m["label"] = m["item_id"] + "  ·  " + m["velocity"] + " mover, " + m["demand_class"]
    return m


@st.cache_resource
def sales_by_id() -> dict[str, pd.DataFrame]:
    s = pd.read_parquet(APP_DATA / "sales.parquet")
    return {k: g.reset_index(drop=True) for k, g in s.groupby("id", sort=False)}


@st.cache_resource
def eval_by_id() -> dict[str, pd.DataFrame]:
    e = pd.read_parquet(APP_DATA / "eval_forecasts.parquet")
    return {k: g.reset_index(drop=True) for k, g in e.groupby("id", sort=False)}


@st.cache_resource
def mu_by_id() -> dict[str, pd.DataFrame]:
    m = pd.read_parquet(APP_DATA / "lgbm_by_fold.parquet")
    return {k: g for k, g in m.groupby("id", sort=False)}


def series_frame(sid: str) -> pd.DataFrame:
    """History + test window for one series, with forecasts joined where they exist."""
    s = sales_by_id()[sid]
    e = eval_by_id()[sid].drop(columns=["id"])
    return s.merge(e, on="date", how="left")


def default_series() -> str:
    m = meta()
    pick = m[(m["cat_id"] == "FOODS") & (m["velocity"] == "fast")].sort_values("mean_daily_sales", ascending=False)
    return pick["id"].iloc[min(10, len(pick) - 1)] if len(pick) else m["id"].iloc[0]


def series_picker(key: str) -> str:
    m = meta()
    c1, c2, c3 = st.columns([1, 1, 2])
    cats = sorted(m["cat_id"].unique())
    d_id = default_series()
    d_row = m.set_index("id").loc[d_id]
    cat = c1.selectbox("Category", cats, index=cats.index(d_row["cat_id"]), key=f"{key}_cat")
    depts = sorted(m.loc[m["cat_id"] == cat, "dept_id"].unique())
    dept = c2.selectbox("Department", depts, index=depts.index(d_row["dept_id"]) if d_row["dept_id"] in depts else 0,
                        key=f"{key}_dept")
    sub = m[m["dept_id"] == dept].sort_values("mean_daily_sales", ascending=False)
    ids = sub["id"].tolist()
    idx = ids.index(d_id) if d_id in ids else 0
    return c3.selectbox("Product (sorted by sales volume)", ids, index=idx,
                        format_func=lambda i: sub.set_index("id").loc[i, "label"], key=f"{key}_item")


def series_context(sid: str) -> tuple[InventoryContext, pd.DatetimeIndex]:
    """Rebuild the pipeline's inventory context for a single series (n = 1)."""
    s = sales_by_id()[sid]
    dates = pd.DatetimeIndex(s["date"])
    folds = table("folds")
    cutoffs = [int(dates.get_loc(pd.Timestamp(c))) for c in folds["cutoff"]]
    test_start = cutoffs[0] + 1
    Y = s["sales"].to_numpy(np.float64)[None, :]
    price = s["price"].to_numpy(np.float64)[None, :]
    F = np.full_like(Y, np.nan)
    e = eval_by_id()[sid]
    F[0, test_start:test_start + len(e)] = e["lgbm"].to_numpy()
    mu = mu_by_id()[sid]
    mu_by_fold = {int(f): g.sort_values("offset")["mu"].to_numpy(np.float64)[None, :] for f, g in mu.groupby("fold")}
    cls = np.array([meta().set_index("id").loc[sid, "demand_class"]])
    calib_folds = int((folds["role"] == "calibration").sum())
    ctx = InventoryContext(Y, price, F, mu_by_fold, cutoffs, test_start, len(dates), calib_folds,
                           28, cls, table("pooled_quantiles"))
    return ctx, dates
