import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stocksense.data.load import Panel  # noqa: E402


@pytest.fixture
def toy_panel() -> Panel:
    """Six series x 500 days of Poisson demand with a weekly pattern, plus a December spike."""
    rng = np.random.default_rng(0)
    T, n = 500, 6
    dates = pd.date_range("2014-01-01", periods=T, freq="D")
    base = np.array([0.3, 1, 2, 5, 8, 12])[:, None]
    weekly = 1 + 0.3 * (dates.dayofweek.to_numpy() >= 5)
    Y = rng.poisson(base * weekly).astype(np.float32)
    Y[0, :40] = 0
    meta = pd.DataFrame({"id": [f"I{i}_S1" for i in range(n)], "item_id": [f"I{i}" for i in range(n)],
                         "dept_id": ["D1"] * 3 + ["D2"] * 3, "cat_id": ["C1"] * n, "store_id": ["S1"] * n,
                         "state_id": ["CA"] * n})
    cal = pd.DataFrame({"date": dates, "wm_yr_wk": (np.arange(T) // 7), "event_name_1": None, "event_type_1": None,
                        "event_name_2": None, "event_type_2": None, "snap_CA": (dates.day <= 10).astype(int)})
    cal.loc[cal["date"] == "2014-11-27", ["event_name_1", "event_type_1"]] = ["Thanksgiving", "National"]
    price = np.full((n, T), 2.0, np.float32)
    has = Y > 0
    first = has.argmax(axis=1)
    active = np.arange(T)[None, :] >= first[:, None]
    return Panel(meta=meta, dates=dates, sales=Y, price=price, calendar=cal, active=active,
                 stockout=np.zeros_like(active))


@pytest.fixture
def cfg() -> dict:
    return {
        "features": {"min_lag": 14, "lags": [14, 21, 28, 364], "rolling_windows": [7, 28]},
        "calendar": {"events": [{"name": "Thanksgiving", "source": "m5", "intensity": 1.0, "pre_window": 7}]},
    }
