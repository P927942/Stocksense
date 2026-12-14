import numpy as np
import pandas as pd

from stocksense.features.build import build_features
from stocksense.features.calendar import event_dates, festival_features


def test_no_leakage(toy_panel, cfg):
    """Changing sales in the last 13 days before a target day must not change its features."""
    fs1 = build_features(toy_panel, cfg)
    t = 450
    toy_panel.sales[:, t - 13:] += 100.0          # tamper with everything newer than t - 14
    fs2 = build_features(toy_panel, cfg)
    f1, f2 = fs1.frame(t, t + 1), fs2.frame(t, t + 1)
    pd.testing.assert_frame_equal(f1, f2)


def test_leakage_detected_when_too_recent(toy_panel, cfg):
    """Sanity check of the test itself: data at t - 14 does feed day t."""
    fs1 = build_features(toy_panel, cfg)
    t = 450
    toy_panel.sales[:, t - 14] += 100.0
    fs2 = build_features(toy_panel, cfg)
    assert not fs1.frame(t, t + 1).equals(fs2.frame(t, t + 1))


def test_lag_and_rolling_values(toy_panel, cfg):
    fs = build_features(toy_panel, cfg)
    Y = toy_panel.sales
    t = 300
    assert fs.matrix["lag_14"][3, t] == Y[3, t - 14]
    assert np.isclose(fs.matrix["rmean_7"][3, t], Y[3, t - 20: t - 13].mean())
    assert np.isnan(fs.matrix["lag_364"][0, 100])


def test_frame_is_series_major(toy_panel, cfg):
    fs = build_features(toy_panel, cfg)
    df = fs.frame(400, 410)
    assert len(df) == toy_panel.n * 10
    assert (df["item_code"].iloc[:10] == df["item_code"].iloc[0]).all()


def test_festival_features_count_down(toy_panel, cfg):
    ev = event_dates(cfg["calendar"], toy_panel.calendar)
    assert len(ev) == 1
    f = festival_features(toy_panel.dates, ev)
    tg = pd.Timestamp("2014-11-27")
    assert f.loc[tg, "fest_today"] == 1.0
    assert f.loc[tg - pd.Timedelta(days=3), "fest_days_to_next"] == 3
    assert f.loc[tg - pd.Timedelta(days=3), "fest_pre_window"] == 1.0
    assert f.loc[tg + pd.Timedelta(days=2), "fest_days_since_last"] == 2
    assert f.loc[tg - pd.Timedelta(days=20), "fest_ramp"] == 0.0


def test_explicit_dates_calendar():
    cal = {"events": [{"name": "Diwali", "intensity": 1.0, "pre_window": 14, "dates": ["2025-10-20"]}]}
    ev = event_dates(cal)
    f = festival_features(pd.date_range("2025-10-01", "2025-10-31"), ev)
    assert f.loc["2025-10-20", "fest_today"] == 1.0
    assert f.loc["2025-10-10", "fest_ramp"] > 0
