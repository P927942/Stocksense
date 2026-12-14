import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import data, ui

ui.page_header("Policy comparison", "All products in scope, simulated together. Lower and further right is better.")

fr = data.table("policy_frontier")
s = data.summary()
inv = s["inventory"]

rows = []
for pol, v in inv["by_policy"].items():
    rows.append({"Policy (vs seasonal naive)": ui.POLICY_LABELS[pol], "Cost saving, same fill rate": v["cost_saving_same_fill_pct"] / 100,
                 "Stock value saving, same fill rate": v["inventory_value_saving_same_fill_pct"] / 100,
                 "Cost saving, same target": v["cost_saving_same_target_pct"] / 100, "Fill rate at target": v["fill_rate"]})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
    c: st.column_config.NumberColumn(format="percent") for c in rows[0] if c != "Policy (vs seasonal naive)"})
ui.note(f"At the {s['costs']['target_service_level']:.0%} target the seasonal-naive policy achieves a "
        f"{inv['naive_fill_rate']:.1%} fill rate. 'Same fill rate' reads the naive cost off its frontier at the "
        "LightGBM policy's fill rate, so the comparison is like for like.")

st.subheader("Cost against service: the trade-off frontier")
fig = go.Figure()
for pol in ["naive_fixed_ss", "lgbm_normal", "lgbm_conformal"]:
    d = fr[fr["policy"] == pol].sort_values("alpha")
    fig.add_trace(go.Scatter(
        x=d["fill_rate"] * 100, y=d["total_cost"], mode="lines+markers", name=ui.POLICY_LABELS[pol],
        line=dict(color=ui.POLICY_COLORS[pol], width=2), marker=dict(size=8),
        customdata=d["alpha"] * 100,
        hovertemplate="target %{customdata:.1f}%<br>fill rate %{x:.2f}%<br>cost $%{y:,.0f}<extra></extra>"))
orc = fr[fr["policy"] == "oracle"].iloc[0]
fig.add_trace(go.Scatter(x=[orc["fill_rate"] * 100], y=[orc["total_cost"]], mode="markers+text",
                         name=ui.POLICY_LABELS["oracle"], marker=dict(size=11, color=ui.AQUA, symbol="star"),
                         text=["oracle"], textposition="top left", hovertemplate="cost $%{y:,.0f}<extra></extra>"))
fig = ui.layout(fig, 430, y_title="Total cost (USD, holding + lost sales)", x_title="Fill rate achieved (%)")
fig.update_layout(hovermode="closest")
st.plotly_chart(fig, width="stretch")
co = s["costs"]
over = co["holding_cost_annual_pct"] * co["review_period_days"] / 365
cr = co["stockout_cost_pct_of_price"] / (co["stockout_cost_pct_of_price"] + over)
ui.note("Each point is one service-level target (80% to 99%). A curve below and to the right of another "
        "delivers more service for less money. With these cost assumptions a lost sale costs far more than a "
        f"week of holding, so the cost-optimal service level (newsvendor critical ratio) is about {cr:.1%}: "
        "cost keeps falling as the target rises across most of the range.")

st.subheader(f"Results by category at a {s['costs']['target_service_level']:.0%} target")
bc = data.table("policy_by_category")
fig = go.Figure()
for pol in ["naive_fixed_ss", "lgbm_normal", "lgbm_conformal", "oracle"]:
    d = bc[bc["policy"] == pol]
    fig.add_trace(go.Bar(x=d["cat_id"], y=d["total_cost"], name=ui.POLICY_LABELS[pol],
                         marker_color=ui.POLICY_COLORS[pol], hovertemplate="$%{y:,.0f}<extra></extra>"))
fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
st.plotly_chart(ui.layout(fig, 360, y_title="Total cost (USD)"), width="stretch")

st.subheader("Does the saving survive different assumptions?")
st.caption(f"{ui.POLICY_LABELS[inv['best_policy']]} vs seasonal naive, both at the "
           f"{s['costs']['target_service_level']:.0%} target.")
c1, c2 = st.columns(2, gap="large")


def saving(df: pd.DataFrame, key: str) -> pd.DataFrame:
    p = df.pivot(index=key, columns="policy", values="total_cost")
    q = df.pivot(index=key, columns="policy", values="fill_rate")
    b = inv["best_policy"]
    return pd.DataFrame({key: p.index, "saving_pct": 100 * (1 - p[b] / p["naive_fixed_ss"]),
                         "fill_naive": q["naive_fixed_ss"].values, "fill_lgbm": q[b].values})


lt = saving(data.table("sensitivity_lead_time"), "lead_time")
fig = go.Figure(go.Bar(x=[f"{v} day" + ("s" if v > 1 else "") for v in lt["lead_time"]], y=lt["saving_pct"], marker_color=ui.BLUE,
                       text=[f"{v:.1f}%" for v in lt["saving_pct"]], textposition="outside",
                       hovertemplate="%{y:.1f}%<extra></extra>"))
fig = ui.layout(fig, 300, y_title="Cost saving vs naive (%)", x_title="Lead time", legend=False)
c1.plotly_chart(fig, width="stretch")
sc = saving(data.table("sensitivity_stockout_cost"), "stockout_cost_pct")
fig = go.Figure(go.Bar(x=[f"{v:.0%}" for v in sc["stockout_cost_pct"]], y=sc["saving_pct"], marker_color=ui.BLUE,
                       text=[f"{v:.1f}%" for v in sc["saving_pct"]], textposition="outside",
                       hovertemplate="%{y:.1f}%<extra></extra>"))
fig = ui.layout(fig, 300, y_title="Cost saving vs naive (%)", x_title="Lost-sale cost (% of price)", legend=False)
c2.plotly_chart(fig, width="stretch")
ui.note("Same service target in both charts. Savings at the same target also reflect any difference in fill rate; "
        "the headline figure above corrects for that by comparing at equal achieved fill rate.")

with st.expander("Full frontier table"):
    show = fr.copy()
    show["policy"] = show["policy"].map(ui.POLICY_LABELS)
    st.dataframe(show[["policy", "alpha", "fill_rate", "total_cost", "holding_cost", "stockout_cost",
                       "avg_inventory_value", "stockout_days_pct"]].round(4), hide_index=True, width="stretch")
