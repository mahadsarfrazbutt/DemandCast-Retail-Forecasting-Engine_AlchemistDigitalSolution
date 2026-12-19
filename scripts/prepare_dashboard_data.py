"""One-time offline builder for compact `dashboard_data/` assets.

Reads existing pipeline outputs in chunks so the 4 GB feature file and large
forecast CSVs are never loaded into memory at once. Leaves all original data,
models, and pipeline scripts untouched.
"""

from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_FILE = DATA_DIR / "features" / "forecasting_features.csv"
FORECAST_14_FILE = PROJECT_ROOT / "outputs" / "forecasts" / "forecast_14_day.csv"
FORECAST_30_FILE = PROJECT_ROOT / "outputs" / "forecasts" / "forecast_30_day.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "dashboard_data"

CHUNK_SIZE = 200_000
HISTORY_DAYS = 90
SEED = 42

# Include `.deps` only if LightGBM is not already importable, so this offline
# script can extract feature importances once without needing LightGBM at runtime.
DEPS_DIR = PROJECT_ROOT / ".deps"
if DEPS_DIR.exists() and str(DEPS_DIR) not in sys.path:
    sys.path.insert(0, str(DEPS_DIR))


def copy_reference_tables():
    """Copy small static reference CSVs into dashboard_data/."""
    for name in ("stores.csv", "suppliers.csv", "product_supplier_map.csv", "promotions.csv"):
        src = PROCESSED_DIR / name
        if src.exists():
            shutil.copy2(src, OUT_DIR / name)
            print(f"Copied {name}")


def extract_feature_importances():
    """Extract split feature importances from saved LightGBM model text files."""
    try:
        import lightgbm as lgb
    except ImportError:
        print("LightGBM not available; skipping feature_importances.csv extraction.")
        return

    rows = []
    for quantile, filename in (("P10", "lightgbm_p10.txt"), ("P50", "lightgbm_p50.txt"), ("P90", "lightgbm_p90.txt")):
        model_path = MODELS_DIR / filename
        if not model_path.exists():
            continue
        booster = lgb.Booster(model_file=str(model_path))
        names = booster.feature_name()
        scores = booster.feature_importance(importance_type="split")
        for feat, score in zip(names, scores):
            rows.append({
                "Model": f"LightGBM {quantile}",
                "Feature": feat,
                "Importance": int(score),
            })

    if rows:
        imp_df = pd.DataFrame(rows)
        imp_df.to_csv(OUT_DIR / "feature_importances.csv", index=False)
        print(f"Saved feature_importances.csv ({len(imp_df):,} rows)")


def prepare_forecasts_parquet(src_path, dst_name, allowed_pairs):
    """Read a large forecast CSV in chunks and write a compact Parquet file."""
    if not src_path.exists():
        print(f"Missing {src_path.name}; skipping {dst_name}.")
        return set()

    usecols = [
        "ForecastDate",
        "ForecastOrigin",
        "StoreID",
        "StockCode",
        "ProductCategory",
        "RecordOrigin",
        "ModelName",
        "P10",
        "P50",
        "P90",
    ]
    parts = []
    seen_pairs = set()

    for chunk in pd.read_csv(src_path, usecols=usecols, chunksize=CHUNK_SIZE, low_memory=False):
        chunk["StoreID"] = chunk["StoreID"].astype(str)
        chunk["StockCode"] = chunk["StockCode"].astype(str)
        if allowed_pairs is not None:
            mask = pd.MultiIndex.from_frame(chunk[["StoreID", "StockCode"]]).isin(allowed_pairs)
            chunk = chunk[mask]
        if chunk.empty:
            continue

        # Aggregate duplicate origin splits only if identical keys remain compact.
        chunk["ForecastDate"] = pd.to_datetime(chunk["ForecastDate"], errors="coerce")
        chunk["ForecastOrigin"] = pd.to_datetime(chunk["ForecastOrigin"], errors="coerce")
        for col in ("P10", "P50", "P90"):
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("float32")
        for col in ("StoreID", "StockCode", "ProductCategory", "RecordOrigin", "ModelName"):
            chunk[col] = chunk[col].astype("category")

        seen_pairs.update(zip(chunk["StoreID"].astype(str), chunk["StockCode"].astype(str)))
        parts.append(chunk)

    if not parts:
        print(f"No rows selected from {src_path.name}.")
        return set()

    result = pd.concat(parts, ignore_index=True)
    result.to_parquet(OUT_DIR / dst_name, index=False, compression="snappy")
    size_mb = (OUT_DIR / dst_name).stat().st_size / (1024 * 1024)
    print(f"Saved {dst_name}: {len(result):,} rows, {len(seen_pairs):,} StorexSKU pairs, {size_mb:.2f} MB")
    return seen_pairs


def select_representative_pairs(features_path, top_skus=16):
    """Select all stores x top active SKUs supported by historical demand data.

    Keeping all 12 stores x top 16 SKUs preserves broad store coverage while
    keeping dashboard Parquet files compact for Streamlit Community Cloud.
    """
    if not features_path.exists():
        return None, None

    sku_totals = {}
    max_date = None
    for chunk in pd.read_csv(
        features_path,
        usecols=["Date", "DailyDemand", "StockCode"],
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        dates = pd.to_datetime(chunk["Date"], errors="coerce")
        chunk_max = dates.max()
        if max_date is None or (pd.notna(chunk_max) and chunk_max > max_date):
            max_date = chunk_max

        chunk["StockCode"] = chunk["StockCode"].astype(str)
        grouped = chunk.groupby("StockCode")["DailyDemand"].sum()
        for sku, total in grouped.items():
            sku_totals[sku] = sku_totals.get(sku, 0.0) + float(total)

    top_codes = [
        sku for sku, _ in sorted(sku_totals.items(), key=lambda x: x[1], reverse=True)[:top_skus]
    ]
    stores_df = pd.read_csv(PROCESSED_DIR / "stores.csv")
    store_ids = stores_df["StoreID"].astype(str).tolist()
    allowed_pairs = {(s, k) for s in store_ids for k in top_codes}
    cutoff_date = max_date - pd.Timedelta(days=HISTORY_DAYS) if max_date is not None else None
    print(f"Selected {len(store_ids)} stores x {len(top_codes)} SKUs = {len(allowed_pairs)} target pairs (history >= {cutoff_date.date() if cutoff_date is not None else 'N/A'})")
    return allowed_pairs, cutoff_date


def prepare_historical_parquet(features_path, allowed_pairs, cutoff_date):
    """Extract recent historical daily demand for selected StorexSKU pairs."""
    if not features_path.exists() or not allowed_pairs:
        print("Skipping historical_demand.parquet (source or pairs unavailable).")
        return set()

    usecols = ["Date", "DailyDemand", "StoreID", "StockCode", "ProductCategory", "RecordOrigin"]
    parts = []
    seen_pairs = set()

    for chunk in pd.read_csv(features_path, usecols=usecols, chunksize=CHUNK_SIZE, low_memory=False):
        chunk["StoreID"] = chunk["StoreID"].astype(str)
        chunk["StockCode"] = chunk["StockCode"].astype(str)
        mask = pd.MultiIndex.from_frame(chunk[["StoreID", "StockCode"]]).isin(allowed_pairs)
        chunk = chunk[mask]
        if chunk.empty:
            continue

        chunk["Date"] = pd.to_datetime(chunk["Date"], errors="coerce")
        if cutoff_date is not None:
            chunk = chunk[chunk["Date"] >= cutoff_date]
        if chunk.empty:
            continue

        chunk["DailyDemand"] = pd.to_numeric(chunk["DailyDemand"], errors="coerce").astype("float32")
        for col in ("StoreID", "StockCode", "ProductCategory", "RecordOrigin"):
            chunk[col] = chunk[col].astype("category")

        seen_pairs.update(zip(chunk["StoreID"].astype(str), chunk["StockCode"].astype(str)))
        parts.append(chunk)

    if not parts:
        print("No historical rows matched.")
        return set()

    result = pd.concat(parts, ignore_index=True)
    result.to_parquet(OUT_DIR / "historical_demand.parquet", index=False, compression="snappy")
    size_mb = (OUT_DIR / "historical_demand.parquet").stat().st_size / (1024 * 1024)
    print(f"Saved historical_demand.parquet: {len(result):,} rows, {len(seen_pairs):,} StorexSKU pairs, {size_mb:.2f} MB")
    return seen_pairs


def generate_simulated_inventory(supported_pairs):
    """Create deterministic educational inventory assumptions for supported pairs.

    Only uses existing supplier mappings from product_supplier_map.csv; never
    invents missing supplier relationships.
    """
    if not supported_pairs:
        return

    map_path = PROCESSED_DIR / "product_supplier_map.csv"
    supplier_lookup = {}
    if map_path.exists():
        pmap = pd.read_csv(map_path)
        supplier_lookup = dict(zip(pmap["StockCode"].astype(str), pmap["SupplierID"].astype(str)))

    rng = np.random.default_rng(SEED)
    rows = []
    for store_id, stock_code in sorted(supported_pairs):
        supplier_id = supplier_lookup.get(stock_code, "")
        lead_time = int(rng.integers(3, 15))       # 3 to 14 days
        available = int(rng.integers(5, 60))       # non-negative simulated stock
        incoming = int(rng.integers(0, 25))
        reserved = int(rng.integers(0, min(10, available + 1)))
        safety = int(rng.integers(3, 18))
        rows.append({
            "StoreID": store_id,
            "StockCode": stock_code,
            "SupplierID": supplier_id,
            "SupplierLeadTimeDays": lead_time,
            "AvailableStock": available,
            "IncomingStock": incoming,
            "ReservedStock": reserved,
            "SafetyStock": safety,
            "RecordOrigin": "simulated_assumption",
            "AssumptionNote": "Deterministic educational assumption (seed=42); not observed inventory.",
        })

    inv_df = pd.DataFrame(rows)
    inv_df.to_csv(OUT_DIR / "simulated_inventory_assumptions.csv", index=False)
    print(f"Saved simulated_inventory_assumptions.csv ({len(inv_df):,} rows)")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    copy_reference_tables()
    extract_feature_importances()

    allowed_pairs, cutoff_date = select_representative_pairs(FEATURES_FILE, top_skus=16)
    hist_pairs = prepare_historical_parquet(FEATURES_FILE, allowed_pairs, cutoff_date)
    fcst30_pairs = prepare_forecasts_parquet(FORECAST_30_FILE, "forecasts_30d.parquet", allowed_pairs)
    fcst14_pairs = prepare_forecasts_parquet(FORECAST_14_FILE, "forecasts_14d.parquet", allowed_pairs)

    supported = hist_pairs | fcst30_pairs | fcst14_pairs
    if allowed_pairs is not None:
        missing = allowed_pairs - supported
        if missing:
            print(f"Note: {len(missing)} target pairs had no rows in the extracted window.")
    generate_simulated_inventory(supported)
    print("Dashboard data preparation complete.")


if __name__ == "__main__":
    main()
