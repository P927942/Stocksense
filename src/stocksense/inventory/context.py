"""Shared inventory-simulation context, used by the pipeline and the Streamlit app (no LightGBM needed)."""

from __future__ import annotations

import numpy as np

from stocksense.inventory import policies as P
from stocksense.inventory.simulator import simulate


class InventoryContext:
    """Everything the policies need, built once and reused by the pipeline and the app."""

    def __init__(self, Y, price, F, mu_by_fold, cutoffs, test_start, test_end, calib_folds, test_days,
                 classes, pooled):
        self.Y, self.price, self.F = Y, price, F
        self.mu_by_fold, self.cutoffs = mu_by_fold, cutoffs
        self.calib_start = test_start
        self.sim_start = test_start + calib_folds * test_days
        self.sim_end = test_end
        self.classes, self.pooled = classes, pooled
        self.resid = Y - F

    def levels(self, policy: str, alpha: float, L: int, R: int) -> tuple[np.ndarray, list[int]]:
        W = L + R
        reviews = P.review_days(self.sim_start, self.sim_end, R)
        if policy == "naive_fixed_ss":
            S = P.naive_levels(self.Y, reviews, W, alpha)
        elif policy == "oracle":
            S = P.oracle_levels(self.Y, reviews, W)
        else:
            mu_rev = P.review_forecasts(self.mu_by_fold, self.cutoffs, reviews, W)
            if policy == "lgbm_normal":
                S = P.normal_levels(mu_rev, self.resid, reviews, self.calib_start, W, alpha)
            else:
                S = P.conformal_levels(mu_rev, self.Y, self.F, reviews, self.calib_start, W, alpha,
                                       self.classes, self.pooled)
        return S, reviews

    def run(self, policy, alpha, costs, L=None, R=None, stockout_pct=None, rows=None, traces=False):
        L = costs["lead_time_days"] if L is None else L
        R = costs["review_period_days"] if R is None else R
        S, _ = self.levels(policy, alpha, L, R)
        rows = slice(None) if rows is None else rows
        s0, s1 = self.sim_start, self.sim_end
        return simulate(self.Y[rows, s0:s1], S[rows], self.price[rows, s0:s1], L, R,
                        costs["holding_cost_annual_pct"],
                        costs["stockout_cost_pct_of_price"] if stockout_pct is None else stockout_pct,
                        costs["order_fixed_cost"], costs["warmup_days"], traces=traces)
