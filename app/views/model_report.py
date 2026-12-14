import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import data, ui

ui.page_header("Model report", "How the forecasts were tested, where they win, and where they don't.")

view = st.segmented_control(
    "Score forecasts against", ["in-stock days", "all days"], default="in-stock days",
    help="In-stock days exclude item-days flagged as probable empty shelves, where recorded sales (0) understate demand.")
view = view or "in-stock days"
ov = data.table("metrics_overall")
ov = ov[ov["view"] == view]
boot = data.table("bootstrap")
boot = boot[boot["view"] == view].set_index("model")
st.subheader(f"Headline accuracy (all products, {view})")
t = ov.copy()
t["Model"] = t["model"].map(ui.MODEL_LABELS)
t["95% CI of WAPE change vs naive"] = [
    "baseline" if m == "naive" else f"{100*boot.loc[m,'ci_low']:+.1f} to {100*boot.loc[m,'ci_high']:+.1f} pts"
    for m in t["model"]]
st.dataframe(t[["Model", "WAPE", "WAPE_vs_naive_pct", "MASE", "bias", "RMSE", "95% CI of WAPE change vs naive"]],
             hide_index=True, width="stretch", column_config={
                 "WAPE": st.column_config.NumberColumn(format="%.3f"),
                 "WAPE_vs_naive_pct": st.column_config.NumberColumn("WAPE vs naive", format="%+.1f%%"),
                 "MASE": st.column_config.NumberColumn(format="%.3f"),
                 "bias": st.column_config.NumberColumn("Bias", format="percent"),
                 "RMSE": st.column_config.NumberColumn(format="%.3f")})
lm = boot.loc["lgbm_vs_ma28"]
if view == "in-stock days":
    ui.note(f"On in-stock days LightGBM beats the strongest simple baseline (28-day moving average) by "
            f"{-100*lm['WAPE_minus_naive']:.1f} WAPE points (95% CI {-100*lm['ci_high']:.1f} to {-100*lm['ci_low']:.1f}). "
            "Switch to 'all days' to see the honest trade-off: LightGBM forecasts demand, so on days when the shelf "
            "was empty it predicts sales that could not happen, which shows up as positive bias against recorded sales.")
else:
    ui.note("Against recorded sales on every day, LightGBM's over-forecast on empty-shelf days costs it accuracy, "
            "and the moving average scores better. For ordering, forecasting demand rather than past sales is the "
            "right target: it is what stock should cover.")
ui.note("WAPE = total absolute error / total sales; at item-store-day level most products sell 0–2 units, so values "
        "near 1 are normal for M5. Confidence intervals: 1,000 bootstrap resamples of products.")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Accuracy by fold")
    bf = data.table("metrics_by_fold")
    bf = bf[bf["view"] == view]
    fig = go.Figure()
    for m in ["naive", "ma28", "tsb", "lgbm"]:
        d = bf[bf["model"] == m]
        fig.add_trace(go.Scatter(x=d["cutoff"], y=d["WAPE"], name=ui.MODEL_LABELS[m], mode="lines+markers",
                                 line=dict(color=ui.MODEL_COLORS[m], width=2), marker=dict(size=8)))
    st.plotly_chart(ui.layout(fig, 340, y_title="WAPE", x_title="Fold (training cut-off)"), width="stretch")
with c2:
    st.subheader("Accuracy by segment")
    sg = data.table("metrics_segments")
    sg = sg[sg["view"] == view]
    seg = st.selectbox("Segment", ["period", "velocity", "demand_class", "cat_id"],
                       format_func=lambda x: {"period": "Festival vs normal days", "velocity": "Fast vs slow movers",
                                              "demand_class": "Demand class", "cat_id": "Category"}[x])
    d = sg[sg["segment"] == seg]
    fig = go.Figure()
    for m in ["naive", "ma28", "tsb", "lgbm"]:
        dm = d[d["model"] == m]
        fig.add_trace(go.Bar(x=dm["value"], y=dm["WAPE"], name=ui.MODEL_LABELS[m], marker_color=ui.MODEL_COLORS[m]))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
    st.plotly_chart(ui.layout(fig, 300, y_title="WAPE"), width="stretch")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("Error as forecasts get older")
    hz = data.table("metrics_horizon").copy()
    hz["week"] = (hz["h"] + 6) // 7          # weekly buckets remove the day-of-week saw-tooth
    wk = hz.groupby(["model", "week"], as_index=False)[["abs_error", "actual"]].sum()
    wk["WAPE"] = wk["abs_error"] / wk["actual"]
    fig = go.Figure()
    for m, name, col in [("naive", "Seasonal naive, weeks after forecast origin", ui.GREY),
                         ("lgbm_by_model_age", "LightGBM, weeks since retrain", ui.BLUE)]:
        d = wk[wk["model"] == m]
        fig.add_trace(go.Scatter(x=d["week"], y=d["WAPE"], name=name, mode="lines+markers",
                                 line=dict(color=col, width=2), marker=dict(size=9)))
    fig = ui.layout(fig, 320, y_title="WAPE", x_title="Week")
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")
    ui.note("LightGBM only uses data at least 14 days old, so its error depends on how long ago it was retrained "
            "(every 4 weeks), not on the weekly forecast origin. Scored on all days.")
with c2:
    st.subheader("Are the uncertainty ranges honest?")
    q = data.table("quantile_metrics")
    st.dataframe(q[["quantile", "share_strictly_below", "share_at_or_below", "pinball_loss"]], hide_index=True,
                 width="stretch", column_config={
                     "quantile": st.column_config.NumberColumn("Target", format="percent"),
                     "share_strictly_below": st.column_config.NumberColumn("Actual <", format="percent"),
                     "share_at_or_below": st.column_config.NumberColumn("Actual ≤", format="percent"),
                     "pinball_loss": st.column_config.NumberColumn("Pinball", format="%.3f")})
    fsum = data.summary()["forecast"]
    ui.note(f"Daily sales are whole numbers with many zeros, so a quantile forecast often equals the actual value. "
            f"A calibrated quantile has its target share between the two columns. P10–P90 contains "
            f"{fsum['interval_80_coverage']:.0%} of days (target 80%, inflated by those ties). The ordering policy "
            "calibrates on cumulative 10-day errors, where ties no longer matter.")

st.subheader("What drives the forecast")
c1, c2 = st.columns(2, gap="large")
with c1:
    sh = data.table("shap_importance").head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=sh["mean_abs_shap"], y=sh["feature"], orientation="h",
                           marker_color=[ui.GROUP_COLORS.get(g, ui.GREY) for g in sh["group"]],
                           customdata=sh["group"], hovertemplate="%{y}: %{x:.3f} (%{customdata})<extra></extra>"))
    fig = ui.layout(fig, 420, x_title="Mean |SHAP| (log-demand)", legend=False)
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    ui.note("Colour = feature group: blue lags & rolling stats, orange price & promotion, aqua festival, "
            "yellow calendar, magenta hierarchy. Final fold model, 30,000 sampled training rows.")
with c2:
    fl = data.table("festival_lift")
    fl["date"] = pd.to_datetime(fl["date"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=fl["date"], y=fl["festival_shap_mean"], name="Festival features' push on forecast",
                         marker_color=ui.AQUA))
    fig = ui.layout(fig, 420, y_title="Mean SHAP of festival group (log-demand)")
    ev = data.table("events")
    ev["date"] = pd.to_datetime(ev["date"])
    for _, e in ev[(ev["date"] >= fl["date"].min()) & (ev["date"] <= fl["date"].max())].iterrows():
        fig.add_annotation(x=e["date"], y=1, yref="paper", text=e["name"], showarrow=False, textangle=-90,
                           yanchor="top", xanchor="right", font=dict(size=10, color=ui.MUTED))
    st.plotly_chart(fig, width="stretch")
    ui.note("Thanksgiving and Christmas folds. Bars above zero: the festival features raised the forecast "
            "(the pre-event shopping days); below zero: they lowered it (Thanksgiving Day and Christmas Day, "
            "when stores close or trade short hours).")

st.subheader("Ablation: what each feature group is worth")
ab = data.table("ablation")
if len(ab):
    ab = ab.copy()
    ab["festival_WAPE_change_pct"] = ab["festival_WAPE_change_pct"].map(
        lambda v: "no festival days" if pd.isna(v) else f"{v:+.2f}%")
    st.dataframe(ab[["cutoff", "group_removed", "WAPE_full", "WAPE_without", "WAPE_change_pct",
                     "festival_WAPE_change_pct"]], hide_index=True, width="stretch", column_config={
        "cutoff": "Fold cut-off", "group_removed": "Group removed",
        "WAPE_full": st.column_config.NumberColumn("WAPE, all features", format="%.4f"),
        "WAPE_without": st.column_config.NumberColumn("WAPE without group", format="%.4f"),
        "WAPE_change_pct": st.column_config.NumberColumn("Change, all days", format="%+.2f%%"),
        "festival_WAPE_change_pct": st.column_config.TextColumn("Change, festival days")})
    ui.note("Positive change = the model gets worse without that group, so the group earns its place. "
            "Festival features matter most in the holiday folds; price features add little in this store, "
            "where M5 prices rarely change. Scored on all days.")

with st.expander("Backtest design and data quality"):
    st.dataframe(data.table("folds"), hide_index=True, width="stretch")
    dq = data.summary()["data_quality"]
    st.json(dq, expanded=False)
