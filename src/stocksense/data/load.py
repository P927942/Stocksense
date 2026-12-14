"""Load M5 into a wide panel: one row per store-product series, one column per day.

Wide float32 matrices keep the whole CA_1 scope (3,049 series x ~1,090 days) under 20 MB
per matrix, and make lag / rolling features simple, fast and easy to test for leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from stocksense.config import Config


@dataclass
class Panel:
    meta: pd.DataFrame            # one row per series: id, item_id, dept_id, cat_id, store_id, state_id
    dates: pd.DatetimeIndex       # one entry per column
    sales: np.ndarray             # (n_series, n_days) float32 unit sales
    price: np.ndarray             # (n_series, n_days) float32 sell price, NaN when not on sale
    calendar: pd.DataFrame        # M5 calendar rows aligned to `dates`
    active: np.ndarray = field(default=None)    # True from the first recorded sale onwards
    stockout: np.ndarray = field(default=None)  # True where a zero is probably an empty shelf

    @property
    def n(self) -> int:
        return self.sales.shape[0]

    @property
    def T(self) -> int:
        return self.sales.shape[1]

    def day(self, date) -> int:
        """Column index of a date."""
        return int(self.dates.get_loc(pd.Timestamp(date)))


def load_panel(cfg: Config) -> Panel:
    raw = cfg.path("raw")
    scope = cfg["scope"]

    cal = pd.read_csv(raw / "calendar.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    if "d" not in cal:  # some M5 mirrors drop the d_ column; d_1 is the first calendar day
        cal["d"] = "d_" + (cal.index + 1).astype(str)
    sales = pd.read_csv(raw / "sales_train_evaluation.csv")
    if scope.get("stores"):
        sales = sales[sales["store_id"].isin(scope["stores"])]
    if scope.get("categories"):
        sales = sales[sales["cat_id"].isin(scope["categories"])]
    sales = sales.reset_index(drop=True)

    d_cols = [c for c in sales.columns if c.startswith("d_")]
    d_to_date = dict(zip(cal["d"], cal["date"]))
    col_dates = pd.DatetimeIndex([d_to_date[c] for c in d_cols])
    keep = col_dates >= pd.Timestamp(scope["history_start"])
    d_cols = [c for c, k in zip(d_cols, keep) if k]
    dates = col_dates[keep]

    meta = sales[["item_id", "dept_id", "cat_id", "store_id", "state_id"]].copy()
    meta.insert(0, "id", meta["item_id"] + "_" + meta["store_id"])
    Y = sales[d_cols].to_numpy(dtype=np.float32)

    cal = cal.set_index("date").loc[dates].rename_axis("date").reset_index()

    # Prices are weekly per store-item; spread them onto days.
    sp = pd.read_csv(raw / "sell_prices.csv")
    sp = sp[sp["store_id"].isin(meta["store_id"].unique())]
    sp["id"] = sp["item_id"] + "_" + sp["store_id"]
    wide = sp.pivot_table(index="id", columns="wm_yr_wk", values="sell_price", aggfunc="first")
    wide = wide.reindex(index=meta["id"], columns=sorted(cal["wm_yr_wk"].unique()))
    week_pos = wide.columns.get_indexer(cal["wm_yr_wk"])
    P = wide.to_numpy(dtype=np.float32)[:, week_pos]

    # Active from the first recorded sale: earlier zeros mean "not stocked yet", not "no demand".
    has_sale = Y > 0
    first = np.where(has_sale.any(axis=1), has_sale.argmax(axis=1), Y.shape[1])
    active = np.arange(Y.shape[1])[None, :] >= first[:, None]

    return Panel(meta=meta, dates=dates, sales=Y, price=P, calendar=cal, active=active)


def filled_price(panel: Panel) -> np.ndarray:
    """Prices with gaps filled (forward, then backward, then the series median) for costing."""
    df = pd.DataFrame(panel.price.T).ffill().bfill()
    P = df.to_numpy(dtype=np.float32).T
    med = np.nanmedian(np.where(np.isfinite(P), P, np.nan), axis=1)
    med = np.where(np.isfinite(med), med, 1.0)
    return np.where(np.isfinite(P), P, med[:, None]).astype(np.float32)
