import numpy as np

from stocksense.data.quality import classify_demand, flag_stockouts, validate_panel
from stocksense.evaluation import metrics as M
from stocksense.models import baselines


def test_wape_and_bias():
    a = np.array([0, 2, 4, 4])
    f = np.array([1, 2, 3, 4])
    assert M.wape(a, f) == 2 / 10
    assert M.bias(a, f) == 0.0
    assert M.wape(a, a) == 0.0


def test_mase_perfect_and_naive():
    a = np.array([[1.0, 2, 3], [2, 2, 2]])
    assert M.mase(a, a, np.array([1.0, 1.0])) == 0.0


def test_pinball_and_coverage():
    a = np.array([0.0, 10.0])
    assert M.pinball(a, np.array([0.0, 10.0]), 0.9) == 0.0
    assert M.coverage(a, np.array([5, 5])) == 0.5


def test_seasonal_naive_uses_only_the_past():
    Y = np.arange(60, dtype=np.float32)[None, :]
    f = baselines.seasonal_naive(Y, origin=40, H=14)
    assert f[0, 0] == Y[0, 33]            # h=1 -> same weekday last week
    assert f[0, 7] == Y[0, 33]            # h=8 -> two weeks back, still before the origin
    assert (f < 40).all()


def test_tsb_constant_demand_converges():
    Y = np.full((1, 400), 3.0, np.float32)
    s = baselines.tsb_states(Y, [300])
    assert abs(s[300][0] - 3.0) < 1e-3


def test_validation_and_classes(toy_panel):
    rep = validate_panel(toy_panel)
    assert all(rep["checks"].values())
    cl = classify_demand(toy_panel, end_day=400)
    assert cl.loc[0, "demand_class"] in {"intermittent", "lumpy"}
    assert cl.loc[5, "demand_class"] == "smooth"
    assert cl.loc[5, "velocity"] == "fast"


def test_stockout_flags_long_zero_runs(toy_panel):
    toy_panel.sales[5, 200:230] = 0          # an item selling ~12/day suddenly sells nothing for 30 days
    flags = flag_stockouts(toy_panel)
    assert flags[5, 200:230].all()
    assert not flags[0].any() or flags[0].sum() < 50   # slow item's normal zeros are mostly not flagged
