"""What-If Simulator page: promotional uplift & supplier lead-time scenarios."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import calculations, data_loader

BG_COLOR = "#111318"
GRID_COLOR = "#343B47"
TEXT_COLOR = "#E5E7EB"
BASELINE_COLOR = "#7295C9"
SIMULATED_COLOR = "#55A99B"


def _build_comparison_chart(baseline_demand, adjusted_demand, baseline_reorder, adjusted_reorder):
    """Create a dark-themed side-by-side Plotly comparison chart."""
    fig = go.Figure(
        data=[
            go.Bar(
                name="Baseline",
                x=["Lead-Time Demand (units)", "Reorder Quantity (units)"],
                y=[baseline_demand, baseline_reorder],
                marker_color=BASELINE_COLOR,
                text=[f"{baseline_demand:,.1f}", f"{baseline_reorder:,}"],
                textposition="auto",
            ),
            go.Bar(
                name="Simulated",
                x=["Lead-Time Demand (units)", "Reorder Quantity (units)"],
                y=[adjusted_demand, adjusted_reorder],
                marker_color=SIMULATED_COLOR,
                text=[f"{adjusted_demand:,.1f}", f"{adjusted_reorder:,}"],
                textposition="auto",
            ),
        ]
    )
    fig.update_layout(
        title="Baseline vs. Simulated Lead-Time Demand & Reorder Quantity",
        barmode="group",
        plot_bgcolor=BG_COLOR,
        paper_bgcolor=BG_COLOR,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(gridcolor=GRID_COLOR, showgrid=False),
        yaxis=dict(title="Units", gridcolor=GRID_COLOR, showgrid=True, rangemode="tozero"),
    )
    return fig


def render():
    st.title("What-If Simulator")
    st.caption(
        "Explore how user-assumed promotional uplift and supplier lead times affect "
        "lead-time demand and reorder quantities."
    )

    st.info(
        "**Available data notice:** Source files do not include on-hand stock, incoming stock, "
        "reserved stock, safety stock, or supplier lead-time values. Defaults below are "
        "user-adjustable assumptions, **not** observed inventory or supplier records."
    )

    stores = data_loader.load_stores()
    suppliers = data_loader.load_suppliers()
    product_map = data_loader.load_product_supplier_map()
    forecasts = data_loader.load_forecasts(horizon=30)

    # Store & SKU selection
    sel_col1, sel_col2, sel_col3 = st.columns(3)
    with sel_col1:
        if stores is not None and not stores.empty:
            selected_store = st.selectbox("Store", options=stores["StoreID"].astype(str).tolist(), key="wi_store")
        else:
            selected_store = st.selectbox("Store", options=["ST001"], key="wi_store")

    baseline_daily = None
    with sel_col2:
        if forecasts is not None and not forecasts.empty:
            store_fcst = forecasts[forecasts["StoreID"].astype(str) == selected_store]
            sku_options = sorted(store_fcst["StockCode"].dropna().astype(str).unique().tolist())
            if sku_options:
                selected_sku = st.selectbox("SKU (StockCode)", options=sku_options, key="wi_sku")
                sku_fcst = store_fcst[store_fcst["StockCode"].astype(str) == selected_sku]
                # Prefer LightGBM if available, otherwise take the first model present.
                if "ModelName" in sku_fcst.columns and "LightGBM" in sku_fcst["ModelName"].values:
                    sku_fcst = sku_fcst[sku_fcst["ModelName"] == "LightGBM"]
                baseline_daily = float(sku_fcst["P50"].mean())
            else:
                selected_sku = st.text_input("SKU (StockCode)", value="10002", key="wi_sku_text")
        else:
            sku_options = (
                sorted(product_map["StockCode"].dropna().astype(str).unique().tolist())
                if product_map is not None and not product_map.empty
                else ["10002"]
            )
            selected_sku = st.selectbox("SKU (StockCode)", options=sku_options, key="wi_sku_fallback")

    # Show linked fictional supplier info when available.
    supplier_label = "Not mapped"
    if product_map is not None and suppliers is not None and not product_map.empty:
        match = product_map[product_map["StockCode"].astype(str) == str(selected_sku)]
        if not match.empty:
            sup_id = str(match["SupplierID"].iloc[0])
            sup_row = suppliers[suppliers["SupplierID"].astype(str) == sup_id]
            if not sup_row.empty:
                supplier_label = f"{sup_id} ({sup_row['SupplierType'].iloc[0]}, fictional)"
            else:
                supplier_label = sup_id
    with sel_col3:
        st.text_input("Mapped Supplier", value=supplier_label, disabled=True)

    if baseline_daily is None:
        st.caption(
            "Compact forecast file (`dashboard_data/forecasts_30d.parquet`) is not yet generated. "
            "Enter a baseline daily demand assumption below to test scenarios."
        )
        baseline_daily = st.number_input(
            "Assumed Baseline Daily Demand (units/day)",
            min_value=0.0,
            value=2.0,
            step=0.5,
            key="wi_manual_base",
        )
    else:
        st.caption(f"Baseline daily forecast (30-day mean P50): **{baseline_daily:.2f} units/day**")

    st.divider()
    st.subheader("Scenario Parameters (User Assumptions)")

    c1, c2 = st.columns(2)
    with c1:
        uplift_pct = st.slider(
            "Promotional Uplift (%)",
            min_value=0,
            max_value=150,
            value=0,
            step=5,
            help="User-defined scenario assumption, not a proven causal effect.",
            key="wi_uplift",
        )
        lead_time_days = st.slider(
            "Supplier Lead Time (days)",
            min_value=1,
            max_value=45,
            value=7,
            help="Assumed default of 7 days (not present in suppliers.csv).",
            key="wi_lead_time",
        )
        safety_stock = st.number_input(
            "Safety Stock (units, assumed)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key="wi_safety",
        )
    with c2:
        available_stock = st.number_input(
            "Available Stock (units, assumed)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key="wi_available",
        )
        incoming_stock = st.number_input(
            "Incoming Stock (units, assumed)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key="wi_incoming",
        )
        reserved_stock = st.number_input(
            "Reserved Stock (units, assumed)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key="wi_reserved",
        )

    result = calculations.simulate_reorder_scenario(
        baseline_daily_demand=baseline_daily,
        promo_uplift_percent=uplift_pct,
        lead_time_days=lead_time_days,
        safety_stock=safety_stock,
        available_stock=available_stock,
        incoming_stock=incoming_stock,
        reserved_stock=reserved_stock,
    )

    st.divider()
    st.subheader("Simulation Results")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baseline Daily Demand", f"{result['baseline_daily_demand']:,.2f} units")
    k2.metric(
        "Adjusted Daily Demand",
        f"{result['adjusted_daily_demand']:,.2f} units",
        delta=f"{result['adjusted_daily_demand'] - result['baseline_daily_demand']:+.2f}",
    )
    k3.metric("Inventory Position", f"{result['inventory_position']:,.1f} units")
    k4.metric(
        "Simulated Reorder Qty",
        f"{result['adjusted_reorder_qty']:,} units",
        delta=f"{result['reorder_delta']:+,} vs. baseline",
    )

    fig = _build_comparison_chart(
        result["baseline_lead_time_demand"],
        result["adjusted_lead_time_demand"],
        result["baseline_reorder_qty"],
        result["adjusted_reorder_qty"],
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Calculation Formulas & Assumptions", expanded=False):
        st.markdown(
            "- **Adjusted Daily Demand** = Baseline Daily Forecast × (1 + Promotional Uplift / 100)\n"
            "- **Lead-Time Demand** = Adjusted Daily Demand × Supplier Lead Time\n"
            "- **Inventory Position** = Available Stock + Incoming Stock − Reserved Stock\n"
            "- **Target Stock** = Lead-Time Demand + Safety Stock\n"
            "- **Reorder Quantity** = max(0, ceil(Target Stock − Inventory Position))\n"
            "- Promotional uplift, lead time, safety stock, and stock counts are **user assumptions** for educational scenario testing."
        )
