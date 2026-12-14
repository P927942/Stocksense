"""Global LightGBM models: one Tweedie model for the mean, one quantile model per quantile."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from stocksense.features.build import CATEGORICAL


def _cats(df: pd.DataFrame) -> list[str]:
    return [c for c in CATEGORICAL if c in df.columns]


def train_point(X: pd.DataFrame, y: np.ndarray, params: dict, rounds: int, seed: int = 42) -> lgb.Booster:
    p = dict(params, num_threads=2, seed=seed, deterministic=True)
    ds = lgb.Dataset(X, y, categorical_feature=_cats(X), free_raw_data=True)
    return lgb.train(p, ds, num_boost_round=rounds)


def train_quantile(X: pd.DataFrame, y: np.ndarray, q: float, params: dict, rounds: int,
                   seed: int = 42) -> lgb.Booster:
    p = dict(params, objective="quantile", alpha=q, num_threads=2, seed=seed, deterministic=True)
    ds = lgb.Dataset(X, y, categorical_feature=_cats(X), free_raw_data=True)
    return lgb.train(p, ds, num_boost_round=rounds)


def predict(model: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(X, num_threads=2), 0, None).astype(np.float32)


def contributions(model: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row SHAP values (LightGBM's built-in TreeSHAP). Last column is the bias term."""
    c = model.predict(X, pred_contrib=True, num_threads=2)
    return pd.DataFrame(c, columns=list(X.columns) + ["bias"])
