"""Entry point for the Retail Demand Forecasting & Inventory Planning dashboard."""

import streamlit as st

from dashboard import (
    demand_explorer,
    model_performance,
    purchase_orders,
    what_if_simulator,
)

# Subtle dark-theme adjustments to match the project design palette without
# adding heavy shadows, gradients, or decorative clutter.
DASHBOARD_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }
    [data-testid="stSidebar"] {
        background-color: #1B1F27;
        border-right: 1px solid #343B47;
    }
    [data-testid="stMetric"] {
        background-color: #222731;
        border: 1px solid #343B47;
        border-radius: 6px;
        padding: 0.75rem 1rem;
    }
    hr {
        border-color: #343B47;
    }
</style>
"""

PAGES = {
    "Demand Explorer": demand_explorer.render,
    "Model Performance": model_performance.render,
    "What-If Simulator": what_if_simulator.render,
    "Purchase Order Generator": purchase_orders.render,
}


def main():
    st.set_page_config(
        page_title="Demand Planner Dashboard",
        page_icon=":bar_chart:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.title("Demand Planner")
        st.caption("Task 4 · Educational Retail Analytics")
        st.divider()
        selected_page = st.radio(
            "Navigation",
            options=list(PAGES.keys()),
            label_visibility="collapsed",
        )
        st.divider()
        st.caption(
            "Model outputs are experimental and shown as-is. "
            "See Model Performance for evaluation limitations."
        )

    # Render only the selected page so unused datasets are never loaded.
    PAGES[selected_page]()


if __name__ == "__main__":
    main()
