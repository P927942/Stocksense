"""Day-by-day inventory simulation with periodic review and lost sales, vectorised over series.

Each day: (1) receive orders due today, (2) on review days order up to S, (3) serve demand
from stock; unmet demand is lost. Orders placed on day d arrive at the start of day d + L.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SimResult:
    demand: float
    sold: float
    lost: float
    fill_rate: float
    stockout_days_pct: float      # share of series-days with any lost sale
    avg_inventory_units: float    # mean end-of-day stock per series per day
    avg_inventory_value: float    # USD per series per day
    holding_cost: float
    stockout_cost: float
    ordering_cost: float
    total_cost: float
    orders: int

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def simulate(demand: np.ndarray, S: np.ndarray, price: np.ndarray, lead_time: int, review: int,
             holding_pct: float, stockout_pct: float, order_cost: float = 0.0, warmup: int = 0,
             init: np.ndarray | None = None, traces: bool = False):
    """
    demand: (n, D) actual daily demand
    S:      (n, n_reviews) order-up-to level at each review day (days 0, R, 2R, ...)
    price:  (n, D) unit price used for costs
    init:   (n,) opening stock; defaults to the first order-up-to level
    """
    n, D = demand.shape
    L = int(lead_time)
    on_hand = (S[:, 0] if init is None else init).astype(np.float64).copy()
    pipeline = np.zeros((n, D + L + 1))
    rec = {k: np.zeros((n, D)) for k in ("stock", "sold", "lost", "order", "S")} if traces else None

    tot = dict(demand=0.0, sold=0.0, lost=0.0, so_days=0, inv_units=0.0, inv_value=0.0,
               hold=0.0, so_cost=0.0, ord_cost=0.0, orders=0, days=0)
    h_daily = holding_pct / 365.0
    for d in range(D):
        on_hand += pipeline[:, d]
        q = np.zeros(n)
        if d % review == 0:
            r = d // review
            ip = on_hand + pipeline[:, d + 1:].sum(axis=1)
            q = np.maximum(np.round(S[:, r]) - ip, 0)
            if L == 0:
                on_hand += q
            else:
                pipeline[:, d + L] += q
        dem = demand[:, d]
        sold = np.minimum(on_hand, dem)
        lost = dem - sold
        on_hand -= sold
        if d >= warmup:
            p = price[:, d]
            tot["demand"] += dem.sum()
            tot["sold"] += sold.sum()
            tot["lost"] += lost.sum()
            tot["so_days"] += int((lost > 0).sum())
            tot["inv_units"] += on_hand.sum()
            tot["inv_value"] += (on_hand * p).sum()
            tot["hold"] += (on_hand * p * h_daily).sum()
            tot["so_cost"] += (lost * p * stockout_pct).sum()
            tot["ord_cost"] += order_cost * int((q > 0).sum())
            tot["orders"] += int((q > 0).sum())
            tot["days"] += 1
        if traces:
            rec["stock"][:, d] = on_hand
            rec["sold"][:, d] = sold
            rec["lost"][:, d] = lost
            rec["order"][:, d] = q
            if d % review == 0:
                rec["S"][:, d] = S[:, d // review]
    cells = max(n * tot["days"], 1)
    res = SimResult(
        demand=tot["demand"], sold=tot["sold"], lost=tot["lost"],
        fill_rate=tot["sold"] / max(tot["demand"], 1e-9),
        stockout_days_pct=100 * tot["so_days"] / cells,
        avg_inventory_units=tot["inv_units"] / cells,
        avg_inventory_value=tot["inv_value"] / cells,
        holding_cost=tot["hold"], stockout_cost=tot["so_cost"], ordering_cost=tot["ord_cost"],
        total_cost=tot["hold"] + tot["so_cost"] + tot["ord_cost"], orders=tot["orders"],
    )
    return (res, rec) if traces else res
