import streamlit as st

from app import data, ui

s = data.summary()
inv, fc, scope = s["inventory"], s["forecast"], s["scope"]

ui.page_header(
    "StockSense: from demand forecast to order quantity",
    f"Real M5 Walmart data · store {', '.join(scope['stores'] or ['all'])} · {scope['series']:,} products · "
    f"{scope['folds']} rolling backtest folds, {scope['test_start']} to {scope['test_end']}",
)

best = ui.POLICY_LABELS[inv["best_policy"]]
lg, nv = fc["instock"]["lgbm"], fc["instock"]["naive"]
st.markdown(
    f"#### {best} cuts total inventory cost by **{inv['cost_saving_vs_naive_same_fill_pct']:.1f}%** and stock held "
    f"by **{inv['inventory_value_saving_same_fill_pct']:.1f}%** versus a seasonal-naive policy delivering the same fill rate."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Inventory cost saving", ui.pct(inv["cost_saving_vs_naive_same_fill_pct"]),
          help="Holding + lost-sale cost vs the seasonal-naive policy, interpolated to the same achieved fill rate.")
c2.metric("Stock value saving", ui.pct(inv["inventory_value_saving_same_fill_pct"]),
          help="Average value of stock on hand vs seasonal naive at the same fill rate.")
c3.metric("Forecast error vs baseline", ui.pct(lg["WAPE_vs_naive_pct"], signed=True),
          help="Change in WAPE vs seasonal naive on in-stock days (where recorded sales = demand). Negative is better.")
c4.metric("Forecast bias", ui.pct(100 * lg["bias"], signed=True),
          help="Total forecast vs total demand on in-stock days. Close to zero = no systematic over/under-forecast.")

st.divider()
table_box = st.container()
with table_box:
    st.subheader("Replenishment policies at the target service level")
    r = data.table("policy_results").copy()
    r["Policy"] = r["policy"].map(ui.POLICY_LABELS)
    view = r[["Policy", "total_cost", "cost_vs_naive_pct", "fill_rate", "stockout_days_pct", "avg_inventory_value"]]
    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={
            "total_cost": st.column_config.NumberColumn("Total cost (USD)", format="$%,.0f"),
            "cost_vs_naive_pct": st.column_config.NumberColumn("vs naive", format="%+.1f%%"),
            "fill_rate": st.column_config.NumberColumn("Fill rate", format="percent"),
            "stockout_days_pct": st.column_config.NumberColumn("Stockout days", format="%.2f%%"),
            "avg_inventory_value": st.column_config.NumberColumn("Avg stock value / item", format="$%.2f"),
        },
    )
    ui.note(f"Simulated day by day over the {scope['folds'] - 1} simulation folds with a "
            f"{s['costs']['lead_time_days']}-day lead time and weekly ordering. The oracle knows future demand "
            f"and marks the lower bound; the best LightGBM policy closes "
            f"{inv['oracle_cost_gap_closed_pct']:.0f}% of the gap between naive and oracle.")

st.subheader("How it works")
steps = [
    ("1 · Data", "M5 sales, prices and events; festival calendar from a config file"),
    ("2 · Quality", "Validation, demand classes (ADI/CV²), empty-shelf masking"),
    ("3 · Features", "Lags ≥ 14 days, rolling stats, price, festival countdowns"),
    ("4 · Models", "Seasonal naive, MA, TSB, LightGBM mean + P10/P50/P90"),
    ("5 · Backtest", "7 rolling folds, weekly forecast origins, bootstrap CIs"),
    ("6 · Ordering", "Order-up-to policies simulated day by day with lost sales"),
]
cols = st.columns(len(steps))
for col, (title, body) in zip(cols, steps):
    with col.container(border=True, height=150):
        st.markdown(f"**{title}**")
        st.caption(body)

with st.expander("Assumptions and limitations"):
    co = s["costs"]
    st.markdown(f"""
- **Costs are assumptions** (M5 has none): holding {co['holding_cost_annual_pct']:.0%} of price per year,
  lost sale {co['stockout_cost_pct_of_price']:.0%} of price, lead time {co['lead_time_days']} days, weekly review.
  Sensitivity to lead time and stockout cost is on the *Policy comparison* page.
- **Demand = recorded sales.** Sales lost to empty shelves are not observed. Zero-sale runs that are
  improbable for an item's usual rate are flagged ({s['data_quality'].get('probable_stockout_cells_pct_active', 0):.1f}% of active
  item-days) and excluded from training, but evaluation uses recorded sales as-is.
- **Scope:** one store (CA_1) by default so the pipeline runs on a laptop; set `stores: null` in `configs/base.yaml`
  to run all 10 stores.
- No supplier constraints (minimum order, case packs, shelf capacity) are modelled.
""")
