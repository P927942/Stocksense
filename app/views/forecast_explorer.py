import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import data, ui
from stocksense.evaluation import metrics as M

ui.page_header("Forecast explorer", "Daily forecasts for any product, issued weekly inside each backtest fold.")

sid = data.series_picker("fx")
c1, c0, c2 = st.columns([3, 1, 1])
grain = c0.segmented_control("View", ["Weekly", "Daily"], default="Weekly")
models = c1.multiselect("Forecasts to show", ["naive", "ma28", "tsb", "lgbm"], default=["naive", "lgbm"],
                        format_func=lambda m: ui.MODEL_LABELS[m])
band = c2.toggle("P10–P90 band (daily)", value=True)

df = data.series_frame(sid)
folds = data.table("folds")
events = data.table("events")
events = events[(events["intensity"] >= 0.5)]
test_start = pd.Timestamp(folds["test_start"].iloc[0])

t = df[df["date"] >= test_start]
plot_df, plot_t = df, t
if grain != "Daily":   # weekly totals are far easier to read for low-volume, intermittent items
    def weekly(d):
        return d.set_index("date").select_dtypes("number").resample("W-SUN").sum(min_count=1).reset_index()
    plot_df, plot_t = weekly(df), weekly(t)
    plot_df["stockout_flag"] = False

fig = go.Figure()
if band and grain == "Daily":
    fig.add_trace(go.Scatter(x=t["date"], y=t["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t["date"], y=t["p10"], fill="tonexty", fillcolor="rgba(37,125,224,0.15)",
                             line=dict(width=0), name="P10–P90 interval", hoverinfo="skip"))
fig.add_trace(go.Scatter(x=plot_df["date"], y=plot_df["sales"], name="Actual sales", mode="lines",
                         line=dict(color=ui.INK, width=1.5)))
so = plot_df[plot_df["stockout_flag"].astype(bool)]
if len(so):
    fig.add_trace(go.Scatter(x=so["date"], y=so["sales"], mode="markers", name="Probable empty shelf",
                             marker=dict(color=ui.RED, size=6, symbol="x")))
for m in models:
    fig.add_trace(go.Scatter(x=plot_t["date"], y=plot_t[m], name=ui.MODEL_LABELS[m], mode="lines",
                             line=dict(color=ui.MODEL_COLORS[m], width=2, dash="dot" if m == "naive" else "solid")))
lo, hi = df["date"].min(), df["date"].max()
for _, e in events.iterrows():
    d = pd.Timestamp(e["date"])
    if lo <= d <= hi:
        fig.add_vline(x=d, line=dict(color="#bdbdbd", width=1, dash="dash"))
        fig.add_annotation(x=d, y=1, yref="paper", text=e["name"], showarrow=False, textangle=-90,
                           xanchor="right", yanchor="top", font=dict(size=10, color=ui.MUTED))
fig.add_vrect(x0=lo, x1=test_start, fillcolor="#f4f4f4", line_width=0, layer="below")
fig.add_annotation(x=lo, y=1.0, yref="paper", text="history", showarrow=False, xanchor="left",
                   yanchor="top", font=dict(size=11, color=ui.MUTED))
st.plotly_chart(ui.layout(fig, 440, y_title="Units per week" if grain != "Daily" else "Units per day"), width="stretch")

st.subheader("Accuracy for this product over the backtest")
y = t["sales"].to_numpy()
ok = ~t["stockout_flag"].astype(bool).to_numpy()
rows = []
for m in ["naive", "ma28", "tsb", "lgbm"]:
    f = t[m].to_numpy()
    rows.append({"Model": ui.MODEL_LABELS[m], "WAPE, in-stock days": M.wape(y[ok], f[ok]) if ok.any() else np.nan,
                 "WAPE, all days": M.wape(y, f), "Bias, all days": M.bias(y, f),
                 "MAE (units/day)": float(np.abs(f - y).mean())})
c1, c2 = st.columns([3, 2], gap="large")
c1.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
    "WAPE, in-stock days": st.column_config.NumberColumn(format="percent"),
    "WAPE, all days": st.column_config.NumberColumn(format="percent"),
    "Bias, all days": st.column_config.NumberColumn(format="percent"),
    "MAE (units/day)": st.column_config.NumberColumn(format="%.2f"),
})
info = data.meta().set_index("id").loc[sid]
c2.markdown(f"""
**{info['item_id']}** · {info['dept_id']} · store {info['store_id']}

- Demand class: **{info['demand_class']}** (ADI {info['adi']:.2f}, CV² {info['cv2']:.2f})
- Velocity: **{info['velocity']}**, {info['mean_daily_sales']:.2f} units/day before the backtest
- Probable empty-shelf days in the test window: **{(~ok).sum()}**
- Within the P10–P90 band: **{np.mean((y >= t['p10']) & (y <= t['p90'])):.0%}** of days
""")
ui.note("Shaded area = training history. Each test day is forecast from the start of its week (horizon 1–7 days), "
        "using a model retrained every 28 days. Dashed lines mark major events from the calendar config.")
