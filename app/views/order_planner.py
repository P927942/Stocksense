import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import data, ui
from stocksense.inventory.policies import POLICIES

ui.page_header("Order planner", "Pick a product and your service target; see how much to order and how each policy "
               "would have performed, day by day.")

co = data.costs()
sid = data.series_picker("op")
c1, c2, c3, c4 = st.columns(4)
alpha = c1.select_slider("Service level target", options=co["service_levels"], value=co["target_service_level"],
                         format_func=lambda a: f"{a:.1%}".replace(".0%", "%"))
L = c2.slider("Lead time (days)", 1, 7, co["lead_time_days"])
hold = c3.slider("Holding cost (% of price / year)", 5, 60, int(100 * co["holding_cost_annual_pct"]), step=5) / 100
so_pct = c4.slider("Lost-sale cost (% of price)", 5, 100, int(100 * co["stockout_cost_pct_of_price"]), step=5) / 100
R = co["review_period_days"]
costs = dict(co, holding_cost_annual_pct=hold, stockout_cost_pct_of_price=so_pct)

ctx, dates = data.series_context(sid)
results, traces = {}, {}
for pol in POLICIES:
    res, rec = ctx.run(pol, alpha, costs, L=L, R=R, traces=True)
    results[pol], traces[pol] = res, rec
sim_dates = dates[ctx.sim_start:ctx.sim_end]

# -- recommendation at the most recent review
best = data.summary()["inventory"]["best_policy"]
tr = traces[best]
last_review = (len(sim_dates) - 1) // R * R
S_last = tr["S"][0, last_review]
q_last = tr["order"][0, last_review]
stock_before = tr["stock"][0, last_review - 1] if last_review > 0 else np.nan
st.info(f"**Recommendation for the week of {sim_dates[last_review]:%d %b %Y}:** order **{q_last:.0f} units** "
        f"(order-up-to level {S_last:.0f}, stock at close of the previous day {stock_before:.0f}) "
        f"with the {ui.POLICY_LABELS[best]} policy (lowest cost in the backtest) at a {alpha:.1%} target "
        f"and {L}-day lead time.")

# -- KPIs per policy
rows = []
for pol, r in results.items():
    rows.append({"Policy": ui.POLICY_LABELS[pol], "Total cost": r.total_cost, "Fill rate": r.fill_rate,
                 "Stockout days": r.stockout_days_pct / 100, "Lost units": r.lost,
                 "Avg units on hand": r.avg_inventory_units})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
    "Total cost": st.column_config.NumberColumn("Total cost (USD)", format="$%.2f"),
    "Fill rate": st.column_config.NumberColumn(format="percent"),
    "Stockout days": st.column_config.NumberColumn(format="percent"),
    "Lost units": st.column_config.NumberColumn(format="%.0f"),
    "Avg units on hand": st.column_config.NumberColumn(format="%.1f"),
})

# -- trajectory chart
pol = st.radio("Show stock trajectory for", POLICIES, index=POLICIES.index(best), horizontal=True,
               format_func=lambda p: ui.POLICY_LABELS[p])
tr = traces[pol]
demand = ctx.Y[0, ctx.sim_start:ctx.sim_end]
fig = go.Figure()
fig.add_trace(go.Bar(x=sim_dates, y=demand, name="Demand (recorded sales)", marker_color="#d6d6d6"))
fig.add_trace(go.Scatter(x=sim_dates, y=tr["stock"][0], name="Stock on hand (end of day)", mode="lines",
                         line=dict(color=ui.POLICY_COLORS[pol], width=2, shape="hv")))
rev = np.arange(0, len(sim_dates), R)
fig.add_trace(go.Scatter(x=sim_dates[rev], y=tr["S"][0, rev], name="Order-up-to level", mode="markers",
                         marker=dict(symbol="line-ew-open", size=14, color=ui.INK, line=dict(width=2))))
orders = tr["order"][0]
oi = np.where(orders > 0)[0]
fig.add_trace(go.Scatter(x=sim_dates[oi], y=orders[oi], name="Order placed (units)", mode="markers",
                         marker=dict(symbol="triangle-up", size=10, color=ui.AQUA)))
lost = tr["lost"][0]
li = np.where(lost > 0)[0]
fig.add_trace(go.Scatter(x=sim_dates[li], y=lost[li], name="Lost sales", mode="markers",
                         marker=dict(symbol="x", size=8, color=ui.RED)))
warm = sim_dates[min(co["warmup_days"], len(sim_dates) - 1)]
fig.add_vrect(x0=sim_dates[0], x1=warm, fillcolor="#f4f4f4", line_width=0, layer="below")
st.plotly_chart(ui.layout(fig, 420, y_title="Units"), width="stretch")
ui.note(f"Weekly review, {L}-day lead time, lost sales. The grey band is the {co['warmup_days']}-day warm-up "
        "excluded from costs. Each order covers demand until the next order arrives "
        f"({L + R} days), so the order-up-to level is a forecast of that window plus a safety buffer.")
