"""Relative-path, cached data loaders for the dashboard.

All loaders read compact dashboard-ready datasets from `dashboard_data/` or
small existing evaluation CSVs under `outputs/` and `data/processed/`.
The 4 GB `data/features/forecasting_features.csv` file is never accessed here.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DATA_DIR = PROJECT_ROOT / "dashboard_data"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _read_csv_safe(path):
    """Return a DataFrame or None when a file is missing or unreadable."""
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def _read_parquet_safe(path):
    """Return a DataFrame from Parquet or None when missing or unreadable."""
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except (OSError, ValueError, ImportError):
        return None


def _first_existing(candidates):
    """Prefer compact `dashboard_data/` files, falling back to small repo CSVs."""
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


@st.cache_data(show_spinner=False)
def load_stores():
    path = _first_existing([
        DASHBOARD_DATA_DIR / "stores.csv",
        PROCESSED_DIR / "stores.csv",
    ])
    return _read_csv_safe(path)


@st.cache_data(show_spinner=False)
def load_suppliers():
    path = _first_existing([
        DASHBOARD_DATA_DIR / "suppliers.csv",
        PROCESSED_DIR / "suppliers.csv",
    ])
    return _read_csv_safe(path)


@st.cache_data(show_spinner=False)
def load_product_supplier_map():
    path = _first_existing([
        DASHBOARD_DATA_DIR / "product_supplier_map.csv",
        PROCESSED_DIR / "product_supplier_map.csv",
    ])
    return _read_csv_safe(path)


@st.cache_data(show_spinner=False)
def load_promotions():
    path = _first_existing([
        DASHBOARD_DATA_DIR / "promotions.csv",
        PROCESSED_DIR / "promotions.csv",
    ])
    return _read_csv_safe(path)


@st.cache_data(show_spinner=False)
def load_model_comparison(causal=False):
    subdir = "causal_backtesting" if causal else "backtesting"
    name = "causal_comparison.csv" if causal else "backtest_comparison.csv"
    path = _first_existing([
        DASHBOARD_DATA_DIR / name,
        OUTPUTS_DIR / subdir / "model_comparison.csv",
    ])
    return _read_csv_safe(path)


@st.cache_data(show_spinner=False)
def load_metrics_by_group(causal=False):
    subdir = "causal_backtesting" if causal else "backtesting"
    name = "causal_metrics_by_group.csv" if causal else "metrics_by_group.csv"
    path = _first_existing([
        DASHBOARD_DATA_DIR / name,
        OUTPUTS_DIR / subdir / "metrics_by_group.csv",
    ])
    return _read_csv_safe(path)


@st.cache_data(show_spinner=False)
def load_demand_segment_summary():
    path = _first_existing([
        DASHBOARD_DATA_DIR / "demand_segment_summary.csv",
        OUTPUTS_DIR / "causal_backtesting" / "demand_segment_summary.csv",
    ])
    return _read_csv_safe(path)


@st.cache_data(show_spinner=False)
def load_feature_importances():
    return _read_csv_safe(DASHBOARD_DATA_DIR / "feature_importances.csv")


@st.cache_data(show_spinner=False)
def load_historical_demand():
    return _read_parquet_safe(DASHBOARD_DATA_DIR / "historical_demand.parquet")


@st.cache_data(show_spinner=False)
def load_forecasts(horizon=30):
    filename = "forecasts_14d.parquet" if horizon == 14 else "forecasts_30d.parquet"
    return _read_parquet_safe(DASHBOARD_DATA_DIR / filename)


@st.cache_data(show_spinner=False)
def load_simulated_inventory():
    return _read_csv_safe(DASHBOARD_DATA_DIR / "simulated_inventory_assumptions.csv")

