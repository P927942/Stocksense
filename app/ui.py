"""Shared look and feel: colours, chart layout, formatting."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# Validated categorical order (blue, orange, aqua, yellow, magenta); grey = baseline / reference.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GREY, INK, MUTED, GRID = "#8a8a8a", "#191919", "#666666", "#ececec"
RED = "#d92d2d"

MODEL_COLORS = {"naive": GREY, "ma28": YELLOW, "tsb": MAGENTA, "lgbm": BLUE, "actual": INK}
MODEL_LABELS = {"naive": "Seasonal naive (baseline)", "ma28": "Moving average 28d", "tsb": "TSB (intermittent)",
                "lgbm": "LightGBM (Tweedie)", "actual": "Actual sales"}
POLICY_COLORS = {"naive_fixed_ss": GREY, "lgbm_normal": ORANGE, "lgbm_conformal": BLUE, "oracle": AQUA}
POLICY_LABELS = {"naive_fixed_ss": "Seasonal naive + fixed safety stock", "lgbm_normal": "LightGBM + normal safety stock",
                 "lgbm_conformal": "LightGBM + calibrated quantile", "oracle": "Oracle (perfect foresight)"}
GROUP_COLORS = {"lags_rolling": BLUE, "price_promo": ORANGE, "festival": AQUA, "calendar": YELLOW, "hierarchy": MAGENTA}


def layout(fig: go.Figure, height: int = 380, y_title: str | None = None, x_title: str | None = None,
           legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=8, r=8, t=36, b=8),
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=13, color=INK),
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cfcfcf", title=x_title, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=y_title, tickfont=dict(color=MUTED))
    return fig


def pct(x: float, digits: int = 1, signed: bool = False) -> str:
    return f"{x:+.{digits}f}%" if signed else f"{x:.{digits}f}%"


def usd(x: float) -> str:
    return f"${x:,.0f}"


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def note(text: str) -> None:
    st.markdown(f"<div style='color:{MUTED};font-size:0.9rem'>{text}</div>", unsafe_allow_html=True)
