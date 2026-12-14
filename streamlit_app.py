"""StockSense Streamlit app. Run locally with:  streamlit run streamlit_app.py"""

import streamlit as st

st.set_page_config(page_title="StockSense · forecast to order", page_icon="📦", layout="wide")

pages = st.navigation([
    st.Page("app/views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("app/views/forecast_explorer.py", title="Forecast explorer", icon=":material/show_chart:"),
    st.Page("app/views/order_planner.py", title="Order planner", icon=":material/inventory_2:"),
    st.Page("app/views/policy_comparison.py", title="Policy comparison", icon=":material/compare_arrows:"),
    st.Page("app/views/model_report.py", title="Model report", icon=":material/fact_check:"),
])

with st.sidebar:
    st.markdown("**StockSense**")
    st.caption("Probabilistic demand forecasting and inventory optimisation on the M5 (Walmart) dataset.")
    st.caption("[Source code on GitHub](https://github.com/your-username/stocksense)")

pages.run()
