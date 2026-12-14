"""Festival features from a pluggable calendar config (configs/calendar_*.yaml).

The same code builds features for the US (M5) calendar or an Indian festival calendar:
switching markets is one line in configs/base.yaml.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CAP = 30  # days; beyond this an event is "far away"


def event_dates(calendar_cfg: dict, m5_calendar: pd.DataFrame | None = None) -> list[dict]:
    """Resolve each configured event to concrete dates."""
    out = []
    for ev in calendar_cfg["events"]:
        if ev.get("source") == "m5":
            if m5_calendar is None:
                continue
            mask = (m5_calendar["event_name_1"] == ev["name"]) | (m5_calendar["event_name_2"] == ev["name"])
            dates = pd.to_datetime(m5_calendar.loc[mask, "date"]).tolist()
        else:
            dates = [pd.Timestamp(d) for d in ev.get("dates", [])]
        for d in dates:
            out.append({"name": ev["name"], "date": pd.Timestamp(d),
                        "intensity": float(ev["intensity"]), "pre_window": int(ev["pre_window"])})
    return sorted(out, key=lambda e: e["date"])


def festival_features(dates: pd.DatetimeIndex, events: list[dict]) -> pd.DataFrame:
    """One row per date: distance to the next/last event, its intensity, and a pre-event ramp."""
    T = len(dates)
    days = dates.values.astype("datetime64[D]").astype(np.int64)
    to_next = np.full(T, CAP + 1, np.float32)
    next_int = np.zeros(T, np.float32)
    since_last = np.full(T, CAP + 1, np.float32)
    last_int = np.zeros(T, np.float32)
    ramp = np.zeros(T, np.float32)
    today = np.zeros(T, np.float32)
    in_pre = np.zeros(T, np.float32)
    for ev in events:
        e = np.datetime64(ev["date"].date(), "D").astype(np.int64)
        delta = e - days                     # >0: event ahead, 0: today, <0: event passed
        ahead = (delta >= 0) & (delta < to_next)
        to_next = np.where(ahead, delta, to_next)
        next_int = np.where(ahead, ev["intensity"], next_int)
        behind = (delta < 0) & (-delta < since_last)
        since_last = np.where(behind, -delta, since_last)
        last_int = np.where(behind, ev["intensity"], last_int)
        win = (delta >= 0) & (delta <= ev["pre_window"])
        r = ev["intensity"] * (1 - delta / (ev["pre_window"] + 1))
        ramp = np.where(win, np.maximum(ramp, r), ramp)
        in_pre = np.where(win & (delta > 0), 1.0, in_pre)
        today = np.where(delta == 0, np.maximum(today, ev["intensity"]), today)
    return pd.DataFrame({
        "fest_days_to_next": np.minimum(to_next, CAP + 1),
        "fest_next_intensity": next_int,
        "fest_days_since_last": np.minimum(since_last, CAP + 1),
        "fest_last_intensity": last_int,
        "fest_ramp": ramp,
        "fest_pre_window": in_pre,
        "fest_today": today,
    }, index=dates)


def festival_day_mask(dates: pd.DatetimeIndex, events: list[dict], min_intensity: float = 0.5) -> np.ndarray:
    """True on major-event days and their pre-event windows (used for the festival-week segment)."""
    f = festival_features(dates, [e for e in events if e["intensity"] >= min_intensity])
    return ((f["fest_ramp"] > 0) | (f["fest_today"] > 0)).to_numpy()
