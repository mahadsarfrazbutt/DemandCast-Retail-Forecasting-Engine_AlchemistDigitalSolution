# DemandCast – Retail Forecasting Engine

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square&logo=lightgbm&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

**DemandCast** is an end-to-end retail demand forecasting and inventory planning project built on transaction-level retail data extended with synthetic multi-store demand. It combines a data-preparation pipeline, daily time-series feature engineering, direct multi-horizon LightGBM quantile forecasting, a Weekly Seasonal Naive baseline, chronological and causal backtesting, and an interactive Streamlit dashboard.

The project is designed for data science practitioners, analysts, and learners exploring sparse retail demand forecasting, temporal leakage diagnostics, and transparent what-if replenishment simulations.

> **Note:** Model outputs are experimental and shown as-is. Inventory levels, supplier lead times, safety stock, and promotional uplift parameters used in the dashboard simulators are user-adjustable assumptions rather than observed inventory records.

---

## Dashboard Preview

### Demand Explorer

<img width="1919" height="906" alt="image" src="https://github.com/user-attachments/assets/f0cfc7aa-4145-445d-b8b4-668c3486afa6" />


### Model Performance

<img width="1918" height="907" alt="image" src="https://github.com/user-attachments/assets/cb4f378f-c07f-4693-bc98-0da83a1917ed" />


### What-If Simulator

<img width="1919" height="908" alt="image" src="https://github.com/user-attachments/assets/88afd72f-8ee9-4fcb-88b4-48e064483562" />


### Purchase Order Generator

<img width="1919" height="906" alt="image" src="https://github.com/user-attachments/assets/5e0f147b-d2fc-4327-9afd-f3222829e066" />


--

## Key Features

- **Data Processing and Preparation:** Cleans the UCI Online Retail II workbook in `data_cleaning.ipynb`, filters cancellations, returns, nonpositive quantities/prices, and missing identifiers during feature generation, and logs excluded records in `data/features/demand_exclusions.csv`.
- **Synthetic Retail Data Generation:** Generates store, supplier, product-supplier, product-category, and promotion tables alongside synthetic multi-store transaction records (`generate_synthetic_data.py`, `generate_store_demand.py`), keeping original and synthetic rows labeled separately via `RecordOrigin`.
- **Time-Series Feature Engineering:** Builds daily demand series per `(Date, StoreID, StockCode, RecordOrigin)` with calendar features (`DayOfWeek`), lag features (`DemandLag7`, `DemandLag14`, `DemandLag28`), and prior-day rolling means (`RollingMean7`, `RollingMean28`) in `features.py`.
- **Demand Forecasting:** Trains global LightGBM quantile models (`P10`, `P50`, `P90`) for 14-day and 30-day direct horizons using disk-backed `float32` training with a memory guard (`disk_training.py`, `train_models.py`, `forecasting.py`), paired with a Weekly Seasonal Naive baseline.
- **Model Evaluation and Backtesting:** Evaluates models across three rolling chronological folds (`backtesting.py`), audits causal input integrity (`audit_causal_inputs.py`, `diagnose_forecasting.py`), and runs an opt-in causal backtest using cutoff-specific category maps and synthetic demand (`prepare_fold_data.py`, `causal_backtesting.py`).
- **Interactive Dashboard:** Serves four lazy-loaded pages in Streamlit (`app.py`, `dashboard/`) backed by compact Parquet and CSV runtime files in `dashboard_data/`.
- **Inventory and Purchase-Order Simulation:** Provides transparent, formula-based lead-time demand, inventory position, and reorder quantity calculations (`dashboard/calculations.py`) with CSV/JSON export support.

---

## System Architecture

The repository separates the heavy offline forecasting pipeline from the lightweight Streamlit dashboard. Large raw, feature, and full-forecast CSVs are excluded from Git, while compact dashboard-ready assets live under `dashboard_data/`.

```mermaid
flowchart LR
    A[UCI Online Retail II\nonline_retail_II.xlsx] --> B[Data Cleaning\ndata_cleaning.ipynb]
    B --> C[Synthetic Extension\ngenerate_synthetic_data.py\ngenerate_store_demand.py]
    C --> D[Daily Feature Engineering\nfeatures.py]
    D --> E[Model Training & Forecasting\ntrain_models.py\ndisk_training.py\nforecasting.py]
    C --> F[Cutoff-Specific Fold Prep\nprepare_fold_data.py]
    F --> G[Causal Backtesting\ncausal_backtesting.py]
    E --> H[Standard Backtesting\nbacktesting.py]
    E --> I[Dashboard Data Prep\nscripts/prepare_dashboard_data.py]
    G --> I
    H --> I
    I --> J[Compact Assets\ndashboard_data/]
    J --> K[Streamlit Dashboard\napp.py & dashboard/]
```

---

## Technologies and Libraries

Only libraries verified in the project's source files and `requirements.txt` are listed below.

| Category | Technology | Usage in Project |
| :--- | :--- | :--- |
| Language | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) | Core pipeline, scripts, tests, and dashboard |
| Data Handling | ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) | Cleaning, aggregation, feature engineering, evaluation |
| Storage & I/O | ![PyArrow](https://img.shields.io/badge/PyArrow-E5E7EB?style=flat-square&logo=apache&logoColor=black) `openpyxl` | Parquet reading (`dashboard_data/*.parquet`) and `.xlsx` ingestion |
| Forecasting | ![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square&logo=lightgbm&logoColor=white) | Global P10, P50, and P90 quantile regression models |
| Visualization | ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white) | Interactive time-series and model-comparison charts |
| Dashboard | ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) | Multi-page web application (`app.py`) |
| Notebooks | ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white) | Exploratory cleaning notebook (`data_cleaning.ipynb`) |
| System Utilities | `psutil`, `unittest` | Memory guarding in disk-backed training and automated tests |
| Version Control | ![Git](https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white) | Source control with `.gitignore` excluding large artifacts |

*Note: `requirements.txt` contains the minimal dependencies needed to run the Streamlit dashboard (`streamlit`, `plotly`, `pandas`, `pyarrow`). Training and pipeline scripts additionally require `lightgbm`, `numpy`, `openpyxl`, and `psutil`.*

---

## Dataset Information

### 1. Original Data: UCI Online Retail II
The project starts from the transaction-level **UCI Online Retail II** dataset (`online_retail_II.xlsx`, also placed under `data/raw/online_retail_II.xlsx`). It provides historical invoice lines, stock codes, descriptions, quantities, prices, and timestamps.

### 2. Synthetic Data and Multi-Store Extension
Because UCI Online Retail II does not represent a multi-store retail chain with supplier or inventory records, the pipeline extends it with generated tables stored in `data/processed/` (and copied in compact form to `dashboard_data/` where needed):

- `stores.csv` — Fictional store definitions.
- `suppliers.csv` and `product_supplier_map.csv` — Fictional supplier entities and SKU mappings.
- `product_category_map.csv` — Categories inferred from product descriptions.
- `promotions.csv` — Fictional promotion schedule (not used as a historical forecasting feature because it does not represent real promotional effects).
- `synthetic_retail.csv` and `synthetic_store_demand.csv` — Synthetic multi-store transaction and demand records.

All rows in the feature and forecast tables carry a `RecordOrigin` flag so **original** UCI records (with fictional store assignments) and **synthetic** generated records remain distinguishable.

### 3. Simulated Inventory Assumptions
The source data contains **no observed on-hand stock, incoming stock, reserved stock, safety stock, or supplier lead-time records**. The file `dashboard_data/simulated_inventory_assumptions.csv` and the dashboard's What-If Simulator use explicit, user-adjustable assumptions for educational simulation only.

---

## Forecasting Methodology

### Models Implemented
1. **LightGBM Quantile Regression (`models/lightgbm_p10.txt`, `lightgbm_p50.txt`, `lightgbm_p90.txt`):**
   - Trains separate global models for P10, P50, and P90 using direct multi-horizon forecasting (30 leads per origin).
   - Uses categorical features (`StoreID`, `StockCode`, `ProductCategory`, `RecordOrigin`), `LeadDay`, target-date calendar features, and snapshot lag/rolling features computed strictly through the forecast origin.
   - Predictions are clipped at zero, and crossed quantile bounds are adjusted outward around P50.
   - The full pipeline trains on five historical origins spaced 84 days apart, with an inner chronological holdout to select tree counts.
2. **Weekly Seasonal Naive Baseline (`models/seasonal_naive.json`):**
   - Repeats the last seven consecutive observed days ending at the forecast origin.
   - Calibrates P10 and P90 intervals from empirical 10th and 90th percentiles of signed errors pooled by lead day and `RecordOrigin` across three 30-day held-out windows ending at the cutoff.

### Forecast Horizons
- **14-day horizon:** First 14 leads of the 30-day forecast (`outputs/forecasts/forecast_14_day.csv`, `dashboard_data/forecasts_14d.parquet`).
- **30-day horizon:** Full 30-lead forecast (`outputs/forecasts/forecast_30_day.csv`, `dashboard_data/forecasts_30d.parquet`).

### Evaluation Metrics
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **WAPE** (Weighted Absolute Percentage Error)
- **Interval Coverage** (inclusive of P10 and P90 bounds)
- **Mean Interval Width** (in daily demand units)

### Backtesting and Leakage Prevention
Three rolling chronological outer validation folds are evaluated:
- `2011-09-11` to `2011-10-10`
- `2011-10-11` to `2011-11-09`
- `2011-11-10` to `2011-12-09`

During diagnostics (`diagnostic_report.md`), the team identified that the **original backtest** was not strictly out-of-time for synthetic demand and inferred categories because `generate_store_demand.py` computed category maps and simulation rates across the full master file. To address this, `prepare_fold_data.py` fits category maps and synthetic demand separately through each fold's cutoff (`2011-09-10`, `2011-10-10`, `2011-11-09`), and `causal_backtesting.py` evaluates against those cutoff-specific inputs.

---

## Dashboard Pages

Launch the dashboard with `streamlit run app.py`. Navigation is handled in the sidebar, and each page loads only the datasets it needs.

### 1. Demand Explorer
(`dashboard/demand_explorer.py`)
- Plots historical actual daily demand alongside predicted P50 demand and a shaded P10–P90 interval band using Plotly.
- Marks the forecast origin with a vertical divider separating historical actuals from future forecasts.
- Supports selecting store, SKU, model, and horizon from compact Parquet datasets (`historical_demand.parquet`, `forecasts_14d.parquet`, `forecasts_30d.parquet`).

### 2. Model Performance
(`dashboard/model_performance.py`)
- Compares LightGBM against Seasonal Naive and **Original** vs. **Causal** backtest evaluations across pooled folds.
- Includes horizon and `RecordOrigin` filters, KPI cards (WAPE, RMSE, interval width), and grouped bar charts.
- Displays store/category breakdowns, demand-frequency segment summaries, and feature importances when available.

### 3. What-If Simulator
(`dashboard/what_if_simulator.py`)
- Allows users to select a store and SKU, view the mapped fictional supplier, and adjust **simulated assumptions**: promotional uplift percentage, supplier lead time, safety stock, available stock, incoming stock, and reserved stock.
- Computes baseline vs. simulated lead-time demand, inventory position (`Available + Incoming - Reserved`), and reorder quantity (`max(0, ceil(demand × lead_time + safety_stock - inventory_position))`).
- Explicitly notes that all inventory and supplier lead-time defaults are simulated assumptions, not observed records.

### 4. Purchase Order Generator
(`dashboard/purchase_orders.py`)
- Aggregates 30-day mean daily P50 forecasts by Store × SKU, joins fictional supplier mappings and `simulated_inventory_assumptions.csv`, and generates reorder recommendations under a user-selected store filter, model, and promotional uplift percentage.
- Labels rows as `Reorder`, `Sufficient`, or `Inventory Unavailable`, and marks recommendations as `simulated_recommendation`.
- Supports downloading the resulting table as **CSV** or **JSON**.

---

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml                 # Dark theme and headless server configuration
├── dashboard/
│   ├── calculations.py             # Promo uplift, inventory position, reorder formulas
│   ├── data_loader.py              # Cached loaders for dashboard_data/ and outputs/
│   ├── demand_explorer.py          # Demand Explorer page
│   ├── model_performance.py        # Model Performance page
│   ├── purchase_orders.py          # Purchase Order Generator page
│   └── what_if_simulator.py        # What-If Simulator page
├── dashboard_data/                 # Compact tracked datasets for the Streamlit app
│   ├── feature_importances.csv
│   ├── forecasts_14d.parquet
│   ├── forecasts_30d.parquet
│   ├── historical_demand.parquet
│   ├── product_supplier_map.csv
│   ├── promotions.csv
│   ├── simulated_inventory_assumptions.csv
│   ├── stores.csv
│   └── suppliers.csv
├── data/
│   ├── features/                   # Feature docs, exclusions, validation metadata
│   ├── processed/                  # Cleaned maps, synthetic tables, and fold cutoffs
│   └── raw/                        # Raw UCI workbook (excluded from Git)
├── models/                         # Saved LightGBM boosters, Seasonal Naive JSON, notes
├── outputs/
│   ├── backtesting/                # Original chronological backtest tables
│   ├── causal_backtesting/         # Cutoff-specific causal backtest tables
│   ├── diagnostics/                # Sparse-demand and residual diagnostics
│   ├── forecasts/                  # Full forecast CSVs (excluded from Git) & summary
│   └── testing/                    # Pipeline test reports
├── scripts/
│   └── prepare_dashboard_data.py   # Builds compact dashboard_data/ assets
├── tests/                          # Unit tests for backtesting, folds, and models
├── app.py                          # Streamlit dashboard entry point
├── audit_causal_inputs.py          # Verifies causal input integrity
├── backtesting.py                  # Rolling-origin backtest runner
├── causal_backtesting.py           # Opt-in causal backtest runner
├── causal_backtest_report.md       # Verified causal backtest summary
├── compare_causal_results.py       # Compares original vs. causal backtest metrics
├── data_cleaning.ipynb             # Initial data-cleaning notebook
├── diagnose_forecasting.py         # First-fold sparse-demand and interval diagnostics
├── diagnostic_report.md            # Leakage and forecast diagnostic report
├── disk_training.py                # Disk-backed, memory-guarded LightGBM training
├── features.py                     # Daily demand and lag/rolling feature builder
├── forecasting.py                  # 14-day and 30-day forecast exporter
├── forecasting_notes.md            # Notes on running future forecasts
├── generate_store_demand.py        # Category mapping and multi-store demand generator
├── generate_synthetic_data.py      # Synthetic stores, suppliers, and promotions
├── pipeline_checks.py              # Hash and integrity checks
├── prepare_fold_data.py            # Cutoff-specific fold data preparation
├── requirements.txt                # Minimal dashboard runtime dependencies
├── run_pipeline.py                 # End-to-end pipeline orchestrator
├── system_testing_notes.md         # System testing notes
└── train_models.py                 # LightGBM and Seasonal Naive training/calibration
```

---

## Installation and Setup

### 1. Clone the repository
```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dashboard dependencies
```bash
pip install -r requirements.txt
```

### 4. Data availability note
Compact runtime datasets required by the Streamlit dashboard are stored in `dashboard_data/` and explicitly tracked by `.gitignore`.

The following large files are **excluded from GitHub** and are **not** downloaded when cloning the repository:
- `online_retail_II.xlsx` and `data/raw/*.xlsx`
- `data/processed/online_retail_II_clean.xlsx`
- `data/processed/synthetic_retail.csv`
- `data/features/forecasting_features.csv`
- `outputs/forecasts/forecast_14_day.csv` and `outputs/forecasts/forecast_30_day.csv`

If you want to run the **full training/forecasting pipeline** rather than just the dashboard, obtain the original UCI Online Retail II workbook (`online_retail_II.xlsx`), install the additional pipeline packages (`lightgbm`, `numpy`, `openpyxl`, `psutil`), and follow the scripts starting from `run_pipeline.py` or `features.py`.

### 5. Run the Streamlit dashboard
From the project root:
```bash
streamlit run app.py
```

---

## Model Evaluation and Limitations

### Verified Causal Backtest Results
Results below are taken directly from `causal_backtest_report.md` (pooled across the three outer folds and both record origins; coverage is inclusive of both bounds; width is in daily demand units):

| Model | Horizon | MAE | RMSE | WAPE | Coverage | Mean Width |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 14 days | 0.292 | 5.761 | 100.00% | 97.86% | 0.197 |
| LightGBM | 30 days | 0.292 | 6.288 | 100.00% | 97.80% | 0.203 |
| Seasonal Naive | 14 days | 0.543 | 8.439 | 186.05% | 95.55% | 0.000 |
| Seasonal Naive | 30 days | 0.551 | 8.898 | 188.61% | 95.45% | 0.000 |

### Key Limitations
- **Extreme demand sparsity:** In the 30-day causal backtest, 7,063,603 of 7,250,520 observations had zero demand. Because zero is the conditional median on most rows, LightGBM P50 produced zero on the evaluated rows, resulting in 100.00% WAPE and low positive-day coverage (14.75%, positive-day MAE 11.341 units).
- **Zero-width baseline intervals:** Seasonal Naive pooled historical residual quantiles are zero at every lead, producing zero-width intervals. High overall coverage (95.45%–97.86%) is heavily dominated by zero-demand days.
- **Inner holdout preprocessing:** In the causal backtest, the inner LightGBM holdout that selects tree counts uses synthetic data and category maps fitted at the outer fold cutoff rather than independently fitted inner preprocessing.
- **Simulated data and inventory:** Original UCI store assignments are fictional, synthetic validation demand is generated from training-only rates (not observed demand), and all inventory/lead-time inputs in the dashboard simulators are user-adjustable assumptions.
- **Not production-ready:** The forecasting pipeline and dashboard are functional for experimentation, analysis, and portfolio/educational demonstration, but the current models should not be used as the sole basis for automated purchasing or production inventory decisions.

---

## Future Improvements

- **Demand-frequency segmented models and calibration:** Explore separate objectives or interval calibration strategies for intermittent/sparse vs. active SKUs, with a documented pooled fallback.
- **Independent inner-fold preprocessing:** Fit category maps and simulation parameters separately for the inner tree-selection holdout inside each outer fold.
- **Alternative sparse-demand targets:** Evaluate mean/expected-demand models, hurdle/two-stage models, or aggregated weekly forecasts to complement daily median (P50) predictions.
- **Real inventory integration:** Replace `simulated_inventory_assumptions.csv` with actual ERP/WMS stock, incoming PO, and supplier lead-time feeds when deploying to a real retail environment.
- **Expanded dashboard views:** Add actual screenshot assets under `assets/screenshots/` and evaluate deploying the compact `dashboard_data/` app on Streamlit Community Cloud.

---

## Author

**Mahad Sarfraz**
