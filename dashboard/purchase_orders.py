"""Purchase Order Generator page: simulated reorder recommendations & exports."""

from datetime import date
import json

import pandas as pd
import streamlit as st

from dashboard import calculations, data_loader


def _build_recommendations(forecasts, sim_inv, suppliers, product_map, store_filter, uplift_pct, model_name):
    """Build SKU-level simulated reorder recommendations without fabricating missing inventory."""
    fcst = forecasts.copy()
    if "ModelName" in fcst.columns and model_name in fcst["ModelName"].astype(str).values:
        fcst = fcst[fcst["ModelName"].astype(str) == model_name]

    if store_filter != "All Stores":
        fcst = fcst[fcst["StoreID"].astype(str) == store_filter]

    if fcst.empty:
        return pd.DataFrame()

    # Mean daily P50 forecast across the 30-day horizon for each Store x SKU pair.
    agg = (
        fcst.groupby(["StoreID", "StockCode"], as_index=False, observed=True)
        .agg(
            BaselineDailyP50=("P50", "mean"),
            Forecast30dP50=("P50", "sum"),
        )
    )
    agg["StoreID"] = agg["StoreID"].astype(str)
    agg["StockCode"] = agg["StockCode"].astype(str)

    if product_map is not None and not product_map.empty:
        pmap = product_map[["StockCode", "SupplierID"]].copy()
        pmap["StockCode"] = pmap["StockCode"].astype(str)
        agg = agg.merge(pmap, on="StockCode", how="left")
    else:
        agg["SupplierID"] = ""

    if suppliers is not None and not suppliers.empty:
        sup = suppliers[["SupplierID", "SupplierName", "SupplierType"]].copy()
        sup["SupplierID"] = sup["SupplierID"].astype(str)
        agg = agg.merge(sup, on="SupplierID", how="left")
    else:
        agg["SupplierName"] = "Unavailable"
        agg["SupplierType"] = "Unavailable"

    if sim_inv is not None and not sim_inv.empty:
        inv = sim_inv.copy()
        inv["StoreID"] = inv["StoreID"].astype(str)
        inv["StockCode"] = inv["StockCode"].astype(str)
        inv_cols = [
            "StoreID",
            "StockCode",
            "SupplierLeadTimeDays",
            "AvailableStock",
            "IncomingStock",
            "ReservedStock",
            "SafetyStock",
            "RecordOrigin",
        ]
        agg = agg.merge(inv[[c for c in inv_cols if c in inv.columns]], on=["StoreID", "StockCode"], how="left")
    else:
        agg["SupplierLeadTimeDays"] = None
        agg["AvailableStock"] = None
        agg["IncomingStock"] = None
        agg["ReservedStock"] = None
        agg["SafetyStock"] = None
        agg["RecordOrigin"] = "unavailable"

    rows = []
    for _, row in agg.iterrows():
        has_inventory = pd.notna(row["AvailableStock"]) and pd.notna(row["SupplierLeadTimeDays"])
        adj_daily = calculations.apply_promo_uplift(row["BaselineDailyP50"], uplift_pct)

        if has_inventory:
            sim = calculations.simulate_reorder_scenario(
                baseline_daily_demand=row["BaselineDailyP50"],
                promo_uplift_percent=uplift_pct,
                lead_time_days=int(row["SupplierLeadTimeDays"]),
                safety_stock=float(row["SafetyStock"]),
                available_stock=float(row["AvailableStock"]),
                incoming_stock=float(row["IncomingStock"]),
                reserved_stock=float(row["ReservedStock"]),
            )
            inv_pos = round(sim["inventory_position"], 1)
            reorder_qty = sim["adjusted_reorder_qty"]
            status = "Reorder" if reorder_qty > 0 else "Sufficient"
            origin_label = str(row.get("RecordOrigin", "simulated_assumption"))
        else:
            inv_pos = None
            reorder_qty = None
            status = "Inventory Unavailable"
            origin_label = "unavailable"

        rows.append({
            "StoreID": row["StoreID"],
            "StockCode": row["StockCode"],
            "SupplierID": row["SupplierID"] if pd.notna(row["SupplierID"]) and row["SupplierID"] != "" else "Unavailable",
            "SupplierName": row["SupplierName"] if pd.notna(row["SupplierName"]) else "Unavailable",
            "BaselineDailyP50": round(float(row["BaselineDailyP50"]), 3),
            "AdjustedDailyDemand": round(adj_daily, 3),
            "LeadTimeDays": int(row["SupplierLeadTimeDays"]) if has_inventory else None,
            "InventoryPosition": inv_pos,
            "SafetyStock": float(row["SafetyStock"]) if has_inventory else None,
            "RecommendedReorderQty": reorder_qty,
            "Status": status,
            "RecordOrigin": origin_label,
            "DataStatus": "simulated_recommendation",
        })

    return pd.DataFrame(rows).sort_values(["Status", "RecommendedReorderQty"], ascending=[True, False], na_position="last")


def render():
    st.title("Purchase Order Generator")
    st.caption(
        "Review supplier-mapped simulated reorder recommendations and export as CSV or JSON. "
        "Inventory and lead-time inputs are **simulated educational assumptions**, not actual stock records."
    )

    forecasts = data_loader.load_forecasts(horizon=30)
    sim_inv = data_loader.load_simulated_inventory()
    suppliers = data_loader.load_suppliers()
    product_map = data_loader.load_product_supplier_map()
    stores = data_loader.load_stores()

    if forecasts is None or forecasts.empty:
        st.info(
            "Compact forecast data (`dashboard_data/forecasts_30d.parquet`) is not available yet. "
            "Run `scripts/prepare_dashboard_data.py` to generate it from the existing pipeline outputs."
        )
        return

    store_options = ["All Stores"] + (
        sorted(stores["StoreID"].astype(str).unique().tolist())
        if stores is not None and not stores.empty
        else sorted(forecasts["StoreID"].astype(str).unique().tolist())
    )
    model_options = (
        sorted(forecasts["ModelName"].dropna().astype(str).unique().tolist())
        if "ModelName" in forecasts.columns
        else ["LightGBM"]
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        store_filter = st.selectbox("Store Filter", options=store_options, key="po_store")
    with f2:
        model_name = st.selectbox("Forecast Model", options=model_options, key="po_model")
    with f3:
        uplift_pct = st.slider("Scenario Promo Uplift (%)", min_value=0, max_value=100, value=0, step=5, key="po_uplift")

    po_df = _build_recommendations(forecasts, sim_inv, suppliers, product_map, store_filter, uplift_pct, model_name)
    if po_df.empty:
        st.warning("No forecast records match the selected filters.")
        return

    only_reorders = st.checkbox("Show only SKUs with RecommendedReorderQty > 0", value=False, key="po_only_reorder")
    display_df = po_df[po_df["RecommendedReorderQty"].fillna(0) > 0] if only_reorders else po_df

    reorder_rows = po_df[po_df["RecommendedReorderQty"].fillna(0) > 0]
    total_units = int(reorder_rows["RecommendedReorderQty"].sum()) if not reorder_rows.empty else 0

    k1, k2, k3 = st.columns(3)
    k1.metric("Evaluated Store × SKU Rows", f"{len(po_df):,}")
    k2.metric("SKUs Flagged for Reorder", f"{len(reorder_rows):,}")
    k3.metric("Total Recommended Units (Simulated)", f"{total_units:,}")

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Export Simulated Recommendations")
    today_str = date.today().isoformat()

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    json_payload = {
        "generated_date": today_str,
        "data_status": "simulated_recommendation",
        "record_origin_note": "Inventory and lead times are simulated educational assumptions (seed=42), not actual records.",
        "forecast_model": model_name,
        "promo_uplift_percent": uplift_pct,
        "recommendations": display_df.where(pd.notna(display_df), None).to_dict(orient="records"),
    }
    json_bytes = json.dumps(json_payload, indent=2).encode("utf-8")

    exp1, exp2 = st.columns(2)
    exp1.download_button(
        label="Download CSV",
        data=csv_bytes,
        file_name=f"simulated_purchase_orders_{today_str}.csv",
        mime="text/csv",
    )
    exp2.download_button(
        label="Download JSON",
        data=json_bytes,
        file_name=f"simulated_purchase_orders_{today_str}.json",
        mime="application/json",
    )
