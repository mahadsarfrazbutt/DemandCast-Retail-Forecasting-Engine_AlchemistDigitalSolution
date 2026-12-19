"""Model Performance page: LightGBM vs. Seasonal Naive & Original vs. Causal."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import calculations, data_loader

BG_COLOR = "#111318"
GRID_COLOR = "#343B47"
TEXT_COLOR = "#E5E7EB"
MODEL_COLORS = {
    "LightGBM": "#55A99B",
    "SeasonalNaive": "#7295C9",
}
ORIGIN_COLORS = {
    "Causal": "#55A99B",
    "Original": "#D3A65C",
}


def _style_fig(fig, title, yaxis_title=None, xaxis_title=None):
    """Apply consistent dark-theme styling to Plotly figures."""
    fig.update_layout(
        title=title,
        plot_bgcolor=BG_COLOR,
        paper_bgcolor=BG_COLOR,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=xaxis_title, gridcolor=GRID_COLOR, showgrid=True),
        yaxis=dict(title=yaxis_title, gridcolor=GRID_COLOR, showgrid=True),
    )
    return fig


def _render_overview_tab(causal_df, orig_df, selected_horizon, selected_origin):
    st.subheader("Model Comparison (Pooled Across Folds)")
    if causal_df is None or causal_df.empty:
        st.warning("Causal backtest comparison data is not available.")
        return

    c_view = causal_df[
        (causal_df["Horizon"] == selected_horizon)
        & (causal_df["RecordOrigin"] == selected_origin)
    ].copy()

    if not c_view.empty:
        lgbm_row = c_view[c_view["Model"] == "LightGBM"]
        snaive_row = c_view[c_view["Model"] == "SeasonalNaive"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "LightGBM WAPE",
            f"{lgbm_row['WAPEPercent'].iloc[0]:.2f}%" if not lgbm_row.empty else "N/A",
        )
        k2.metric(
            "LightGBM RMSE",
            calculations.format_number(lgbm_row["RMSE"].iloc[0], 3) if not lgbm_row.empty else "N/A",
        )
        k3.metric(
            "Seasonal Naive WAPE",
            f"{snaive_row['WAPEPercent'].iloc[0]:.2f}%" if not snaive_row.empty else "N/A",
        )
        k4.metric(
            "Seasonal Naive Width",
            calculations.format_number(snaive_row["MeanIntervalWidth"].iloc[0], 3) if not snaive_row.empty else "N/A",
        )

    # Combine Original and Causal only with an explicit Evaluation column.
    frames = []
    if causal_df is not None and not causal_df.empty:
        temp = causal_df[
            (causal_df["Horizon"] == selected_horizon)
            & (causal_df["RecordOrigin"] == selected_origin)
        ].copy()
        temp["Evaluation"] = "Causal"
        frames.append(temp)
    if orig_df is not None and not orig_df.empty:
        temp = orig_df[
            (orig_df["Horizon"] == selected_horizon)
            & (orig_df["RecordOrigin"] == selected_origin)
        ].copy()
        temp["Evaluation"] = "Original"
        frames.append(temp)

    if not frames:
        st.info("No matching rows for the selected horizon and record origin.")
        return

    combined = pd.concat(frames, ignore_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_wape = px.bar(
            combined,
            x="Model",
            y="WAPEPercent",
            color="Evaluation",
            barmode="group",
            color_discrete_map=ORIGIN_COLORS,
            text_auto=".1f",
        )
        st.plotly_chart(
            _style_fig(fig_wape, f"WAPE (%) — {selected_horizon}-Day ({selected_origin})", "WAPE (%)"),
            use_container_width=True,
        )
    with c2:
        fig_rmse = px.bar(
            combined,
            x="Model",
            y="RMSE",
            color="Evaluation",
            barmode="group",
            color_discrete_map=ORIGIN_COLORS,
            text_auto=".2f",
        )
        st.plotly_chart(
            _style_fig(fig_rmse, f"RMSE — {selected_horizon}-Day ({selected_origin})", "RMSE (units)"),
            use_container_width=True,
        )

    st.caption(
        "Note: Original and Causal evaluations use different synthetic targets and eligible series "
        "due to cutoff-specific preprocessing, so differences do not isolate model improvement alone."
    )
    st.dataframe(
        combined[
            ["Evaluation", "Model", "Horizon", "RecordOrigin", "MAE", "RMSE", "WAPEPercent", "CoveragePercent", "MeanIntervalWidth"]
        ],
        use_container_width=True,
        hide_index=True,
    )


def _render_group_tab(group_df, selected_horizon, selected_origin, selected_model):
    if group_df is None or group_df.empty:
        st.info("Group-level metrics (`metrics_by_group.csv`) are not available.")
        return

    filtered = group_df[
        (group_df["Horizon"] == selected_horizon)
        & (group_df["RecordOrigin"] == selected_origin)
        & (group_df["Model"] == selected_model)
    ].copy()
    filtered["WAPEPercent"] = pd.to_numeric(filtered["WAPEPercent"], errors="coerce")

    if filtered.empty:
        st.info("No group-level metrics match the selected filters.")
        return

    # Aggregate across folds using observation-weighted averages for readability.
    def _agg_level(level_name, key_col):
        sub = filtered[filtered["GroupLevel"] == level_name].dropna(subset=[key_col])
        if sub.empty:
            return pd.DataFrame()
        return (
            sub.groupby(key_col, as_index=False)
            .agg(
                Observations=("Observations", "sum"),
                ActualDemand=("ActualDemand", "sum"),
                MAE=("MAE", "mean"),
                RMSE=("RMSE", "mean"),
                WAPEPercent=("WAPEPercent", "mean"),
                CoveragePercent=("CoveragePercent", "mean"),
            )
            .sort_values("RMSE", ascending=False)
        )

    col_store, col_cat = st.columns(2)
    with col_store:
        store_df = _agg_level("store", "StoreID")
        if store_df.empty:
            st.caption("No store-level breakdown available for this selection.")
        else:
            all_stores = sorted(store_df["StoreID"].astype(str).unique().tolist())
            chosen_stores = st.multiselect("Filter Stores", options=all_stores, default=all_stores[:8], key="mp_stores")
            plot_df = store_df[store_df["StoreID"].astype(str).isin(chosen_stores)] if chosen_stores else store_df
            fig_store = px.bar(
                plot_df,
                x="StoreID",
                y="RMSE",
                color_discrete_sequence=[MODEL_COLORS.get(selected_model, "#55A99B")],
                hover_data=["WAPEPercent", "MAE", "CoveragePercent"],
            )
            st.plotly_chart(
                _style_fig(fig_store, f"Store RMSE — {selected_model}", "Mean Fold RMSE"),
                use_container_width=True,
            )

    with col_cat:
        cat_df = _agg_level("category", "ProductCategory")
        if cat_df.empty:
            st.caption("No category-level breakdown available for this selection.")
        else:
            all_cats = sorted(cat_df["ProductCategory"].astype(str).unique().tolist())
            chosen_cats = st.multiselect("Filter Categories", options=all_cats, default=all_cats[:10], key="mp_cats")
            plot_df = cat_df[cat_df["ProductCategory"].astype(str).isin(chosen_cats)] if chosen_cats else cat_df
            fig_cat = px.bar(
                plot_df,
                x="ProductCategory",
                y="RMSE",
                color_discrete_sequence=[MODEL_COLORS.get(selected_model, "#7295C9")],
                hover_data=["WAPEPercent", "MAE", "CoveragePercent"],
            )
            st.plotly_chart(
                _style_fig(fig_cat, f"Category RMSE — {selected_model}", "Mean Fold RMSE"),
                use_container_width=True,
            )


def _render_segments_tab(seg_df, selected_horizon, selected_origin):
    if seg_df is None or seg_df.empty:
        st.info("Demand segment summary (`demand_segment_summary.csv`) is not available.")
        return

    sub = seg_df[
        (seg_df["Horizon"] == selected_horizon)
        & (seg_df["RecordOrigin"] == selected_origin)
    ].copy()
    sub["CoveragePercent"] = pd.to_numeric(sub["CoveragePercent"], errors="coerce")
    sub["WAPEPercent"] = pd.to_numeric(sub["WAPEPercent"], errors="coerce")

    if sub.empty:
        st.info("No segment rows match the selected horizon and origin.")
        return

    pos_rows = sub[sub["Segment"] == "positive"]
    if not pos_rows.empty:
        lgbm_pos = pos_rows[pos_rows["Model"] == "LightGBM"]
        snaive_pos = pos_rows[pos_rows["Model"] == "SeasonalNaive"]
        p1, p2 = st.columns(2)
        p1.metric(
            "LightGBM Positive-Demand Coverage",
            f"{lgbm_pos['CoveragePercent'].iloc[0]:.2f}%" if not lgbm_pos.empty else "N/A",
        )
        p2.metric(
            "Seasonal Naive Positive-Demand Coverage",
            f"{snaive_pos['CoveragePercent'].iloc[0]:.2f}%" if not snaive_pos.empty else "N/A",
        )

    fig_seg = px.bar(
        sub,
        x="Segment",
        y="CoveragePercent",
        color="Model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        facet_col="SegmentType",
        hover_data=["Observations", "MAE", "WAPEPercent"],
    )
    st.plotly_chart(
        _style_fig(fig_seg, f"Interval Coverage (%) by Demand Segment — {selected_horizon}-Day", "Coverage (%)"),
        use_container_width=True,
    )
    st.caption("Overall coverage is dominated by zero-demand days; positive-day coverage reflects actual stockout risk.")
    st.dataframe(sub, use_container_width=True, hide_index=True)


def _render_importance_tab(imp_df):
    if imp_df is None or imp_df.empty:
        st.info(
            "Precomputed LightGBM feature importances (`dashboard_data/feature_importances.csv`) "
            "are not available yet. Run `scripts/prepare_dashboard_data.py` to extract them offline "
            "so LightGBM is not required at runtime."
        )
        return

    plot_df = imp_df.sort_values("Importance", ascending=True).tail(20)
    fig_imp = px.bar(
        plot_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Model" if "Model" in plot_df.columns else None,
        color_discrete_sequence=["#55A99B", "#7295C9", "#D3A65C"],
    )
    st.plotly_chart(
        _style_fig(fig_imp, "Top LightGBM Feature Importances (Existing Model)", xaxis_title="Importance"),
        use_container_width=True,
    )


def render():
    st.title("Model Performance")
    st.caption(
        "Evaluation results are read directly from existing backtesting outputs. "
        "These models are **not** production- or inventory-ready."
    )

    with st.expander("Metric Definitions", expanded=False):
        st.markdown(
            "- **WAPE (%)**: Sum of absolute errors divided by sum of actual demand. Undefined when actual demand is zero.\n"
            "- **MAE**: Average absolute error in daily demand units.\n"
            "- **RMSE**: Root mean squared error; penalizes larger demand spikes more heavily.\n"
            "- **Coverage (%)**: Share of actual observations falling inside the P10–P90 interval (inclusive)."
        )

    causal_df = data_loader.load_model_comparison(causal=True)
    orig_df = data_loader.load_model_comparison(causal=False)
    group_df = data_loader.load_metrics_by_group(causal=True)
    seg_df = data_loader.load_demand_segment_summary()
    imp_df = data_loader.load_feature_importances()

    f1, f2, f3 = st.columns(3)
    with f1:
        selected_horizon = st.selectbox("Horizon (days)", options=[14, 30], index=1, key="mp_horizon")
    with f2:
        selected_origin = st.selectbox(
            "Record Origin",
            options=["all_origins", "original", "synthetic"],
            index=0,
            key="mp_origin",
        )
    with f3:
        selected_model = st.selectbox("Model (for breakdowns)", options=["LightGBM", "SeasonalNaive"], key="mp_model")

    tab_overview, tab_groups, tab_segments, tab_importance = st.tabs(
        ["Overview & Original vs. Causal", "Store & Category", "Demand Segments", "Feature Importances"]
    )
    with tab_overview:
        _render_overview_tab(causal_df, orig_df, selected_horizon, selected_origin)
    with tab_groups:
        _render_group_tab(group_df, selected_horizon, selected_origin, selected_model)
    with tab_segments:
        _render_segments_tab(seg_df, selected_horizon, selected_origin)
    with tab_importance:
        _render_importance_tab(imp_df)
