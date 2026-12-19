"""Demand Explorer page: historical actuals vs. forecasts with P10–P90 bands."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import calculations, data_loader

# Dark-theme palette shared with .streamlit/config.toml
BG_COLOR = "#111318"
GRID_COLOR = "#343B47"
TEXT_COLOR = "#E5E7EB"
ACTUAL_COLOR = "#55A99B"      # Teal for historical actual demand
FORECAST_COLOR = "#7295C9"    # Blue for predicted P50 demand
BAND_FILL = "rgba(114, 149, 201, 0.22)"
SPLIT_COLOR = "#D3A65C"       # Amber vertical divider at forecast origin


def _build_demand_chart(hist_df, fcst_df, model_name, store_id, stock_code):
    """Build an interactive Plotly time-series chart with P10–P90 shaded band."""
    fig = go.Figure()

    if not hist_df.empty:
        fig.add_trace(
            go.Scatter(
                x=hist_df["Date"],
                y=hist_df["DailyDemand"],
                mode="lines",
                name="Historical Actual Demand",
                line=dict(color=ACTUAL_COLOR, width=2),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Actual: %{y:,.1f} units<extra></extra>",
            )
        )

    if not fcst_df.empty:
        # Shade between P10 and P90 using Plotly's tonexty fill.
        fig.add_trace(
            go.Scatter(
                x=fcst_df["ForecastDate"],
                y=fcst_df["P90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fcst_df["ForecastDate"],
                y=fcst_df["P10"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=BAND_FILL,
                name="P10–P90 Interval (Experimental)",
                hovertemplate="Date: %{x|%Y-%m-%d}<br>P10: %{y:,.2f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fcst_df["ForecastDate"],
                y=fcst_df["P50"],
                mode="lines+markers",
                name=f"Predicted P50 ({model_name})",
                line=dict(color=FORECAST_COLOR, width=2, dash="dash"),
                marker=dict(size=4, color=FORECAST_COLOR),
                customdata=fcst_df[["P10", "P90"]].values,
                hovertemplate=(
                    "Date: %{x|%Y-%m-%d}<br>"
                    "P50: %{y:,.2f} units<br>"
                    "P10: %{customdata[0]:,.2f} · P90: %{customdata[1]:,.2f}"
                    "<extra></extra>"
                ),
            )
        )

        # Draw a clear boundary separating historical actuals from future forecasts.
        if "ForecastOrigin" in fcst_df.columns and fcst_df["ForecastOrigin"].notna().any():
            origin_date = pd.to_datetime(fcst_df["ForecastOrigin"].iloc[0])
        else:
            origin_date = fcst_df["ForecastDate"].min()

        fig.add_vline(
            x=origin_date,
            line_width=1.5,
            line_dash="dot",
            line_color=SPLIT_COLOR,
        )
        fig.add_annotation(
            x=origin_date,
            y=1,
            yref="paper",
            text="Forecast Origin",
            showarrow=False,
            xanchor="left",
            xshift=6,
            font=dict(color=SPLIT_COLOR, size=11),
        )

    fig.update_layout(
        title=f"Store {store_id} · SKU {stock_code} — Daily Demand & Forecast",
        plot_bgcolor=BG_COLOR,
        paper_bgcolor=BG_COLOR,
        font=dict(color=TEXT_COLOR),
        hovermode="x unified",
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        xaxis=dict(title="Date", gridcolor=GRID_COLOR, showgrid=True),
        yaxis=dict(title="Daily Demand (units)", gridcolor=GRID_COLOR, showgrid=True, rangemode="tozero"),
    )
    return fig


def render():
    st.title("Demand Explorer")
    st.caption(
        "Historical actual demand versus model predictions with experimental P10–P90 intervals. "
        "Synthetic records remain distinguishable where RecordOrigin is available."
    )

    with st.expander("Forecast & Interval Limitations", expanded=False):
        st.markdown(
            "- **LightGBM:** WAPE remains **100%** on the evaluated sparse-demand sample (P50 predicts zero).\n"
            "- **Seasonal Naive:** Prediction interval width remains **zero** at every forecast lead.\n"
            "- **Interval coverage:** LightGBM 30-day positive-demand coverage is **14.75%** "
            "(high overall coverage is driven by zeros).\n"
            "- Experimental intervals are displayed unmodified and do **not** provide reliable inventory protection."
        )

    horizon = st.sidebar.selectbox("Forecast Horizon (days)", options=[14, 30], index=1, key="de_horizon")
    history = data_loader.load_historical_demand()
    forecasts = data_loader.load_forecasts(horizon=horizon)

    if history is None or forecasts is None:
        st.info(
            "Compact time-series files (`dashboard_data/historical_demand.parquet` and "
            f"`dashboard_data/forecasts_{horizon}d.parquet`) are not available yet. "
            "Run `scripts/prepare_dashboard_data.py` to generate them from the existing pipeline outputs."
        )
        return

    # Normalize dates once so filtering and Plotly annotations share a consistent dtype.
    history = history.copy()
    forecasts = forecasts.copy()
    history["Date"] = pd.to_datetime(history["Date"], errors="coerce")
    forecasts["ForecastDate"] = pd.to_datetime(forecasts["ForecastDate"], errors="coerce")
    if "ForecastOrigin" in forecasts.columns:
        forecasts["ForecastOrigin"] = pd.to_datetime(forecasts["ForecastOrigin"], errors="coerce")

    # Build store options from the loaded forecast/history intersection when possible.
    store_options = sorted(
        set(forecasts["StoreID"].dropna().astype(str)) | set(history["StoreID"].dropna().astype(str))
    )
    if not store_options:
        st.warning("No StoreID values were found in the loaded datasets.")
        return

    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        selected_store = st.selectbox("Store", options=store_options, key="de_store")

    # Filter SKUs to the selected store so users never pick an empty combination.
    store_fcst = forecasts[forecasts["StoreID"].astype(str) == selected_store]
    store_hist = history[history["StoreID"].astype(str) == selected_store]
    sku_options = sorted(
        set(store_fcst["StockCode"].dropna().astype(str)) | set(store_hist["StockCode"].dropna().astype(str))
    )
    with filter_col2:
        if not sku_options:
            st.warning(f"No SKUs available for store {selected_store}.")
            return
        selected_sku = st.selectbox("SKU (StockCode)", options=sku_options, key="de_sku")

    sku_fcst = store_fcst[store_fcst["StockCode"].astype(str) == selected_sku]
    sku_hist = store_hist[store_hist["StockCode"].astype(str) == selected_sku]

    model_options = sorted(sku_fcst["ModelName"].dropna().astype(str).unique().tolist()) if "ModelName" in sku_fcst.columns else []
    with filter_col3:
        selected_model = (
            st.selectbox("Model", options=model_options, key="de_model")
            if model_options
            else "N/A"
        )

    if selected_model != "N/A" and "ModelName" in sku_fcst.columns:
        sku_fcst = sku_fcst[sku_fcst["ModelName"].astype(str) == selected_model]

    # Aggregate safely if both original and synthetic origins exist for the same date.
    if not sku_hist.empty:
        hist_plot = (
            sku_hist.dropna(subset=["Date"])
            .groupby("Date", as_index=False)["DailyDemand"]
            .sum()
            .sort_values("Date")
        )
    else:
        hist_plot = pd.DataFrame(columns=["Date", "DailyDemand"])

    if not sku_fcst.empty:
        fcst_plot = (
            sku_fcst.dropna(subset=["ForecastDate"])
            .groupby("ForecastDate", as_index=False)[["P10", "P50", "P90"]]
            .sum()
            .sort_values("ForecastDate")
        )
        if "ForecastOrigin" in sku_fcst.columns and sku_fcst["ForecastOrigin"].notna().any():
            fcst_plot["ForecastOrigin"] = sku_fcst["ForecastOrigin"].dropna().iloc[0]
    else:
        fcst_plot = pd.DataFrame(columns=["ForecastDate", "P10", "P50", "P90"])

    # Compute KPIs without dividing by zero on sparse/empty series.
    total_hist = float(hist_plot["DailyDemand"].sum()) if not hist_plot.empty else 0.0
    avg_daily = float(hist_plot["DailyDemand"].mean()) if not hist_plot.empty else 0.0
    total_fcst = float(fcst_plot["P50"].sum()) if not fcst_plot.empty else 0.0
    zero_share = (
        float((hist_plot["DailyDemand"] == 0).mean() * 100.0)
        if not hist_plot.empty
        else None
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Avg Daily Demand", f"{calculations.format_number(avg_daily, 2)} units")
    kpi2.metric("Total Historical Demand", f"{calculations.format_number(total_hist, 0)} units")
    kpi3.metric(f"{horizon}-Day Forecast (P50)", f"{calculations.format_number(total_fcst, 1)} units")
    kpi4.metric(
        "Historical Zero Days",
        f"{zero_share:.1f}%" if zero_share is not None else "N/A",
    )

    if total_hist == 0 and not hist_plot.empty:
        st.info("This SKU has zero recorded demand in the available historical window. Percentage errors are undefined.")

    if hist_plot.empty and fcst_plot.empty:
        st.warning("No historical or forecast observations found for the selected Store and SKU.")
        return

    fig = _build_demand_chart(hist_plot, fcst_plot, selected_model, selected_store, selected_sku)
    st.plotly_chart(fig, use_container_width=True)

    # Flag zero-width intervals transparently instead of altering them.
    if not fcst_plot.empty:
        mean_width = float((fcst_plot["P90"] - fcst_plot["P10"]).mean())
        if mean_width == 0.0:
            st.caption(
                f"Note: Mean P10–P90 interval width for {selected_model} on this series is 0.0 units "
                "(expected for sparse demand / Seasonal Naive residual quantiles)."
            )
