"""Reproduce one historical fold and inspect sparse-demand forecast behavior."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from backtesting import evaluation_batches, make_folds
from disk_training import train_disk_models
from features import FEATURE_DIR, PROJECT_DIR
from run_pipeline import FULL_CONFIG
from train_models import (
    iter_daily_series, load_lightgbm, predict_lightgbm, seasonal_error_window,
    seasonal_quantiles, summarize_seasonal_errors,
)


OUTPUT_DIR = PROJECT_DIR / "outputs" / "diagnostics"


def residual_diagnostics(path, cutoff, percent):
    origins = [cutoff - pd.Timedelta(days=d) for d in (90, 60, 30)]
    errors = defaultdict(list)
    for series in iter_daily_series(path, origins[0] - pd.Timedelta(days=6), cutoff,
                                    series_percent=percent):
        dates = series["Date"].to_numpy(dtype="datetime64[D]")
        values = series["DailyDemand"].to_numpy(dtype=float)
        for origin in origins:
            residual = seasonal_error_window(dates, values, origin, 30)
            if residual is not None:
                errors[(origin, series["RecordOrigin"].iloc[0])].append(residual)
    pooled = defaultdict(list)
    for (_, record_origin), windows in errors.items():
        pooled[record_origin].extend(windows)
    calibration = summarize_seasonal_errors(pooled, origins, cutoff, 30)
    rows = []
    for record_origin, windows in pooled.items():
        values = np.asarray(windows)
        for lead in range(30):
            column = values[:, lead]
            rows.append({"RecordOrigin": record_origin, "LeadDay": lead + 1, "Windows": len(column),
                         "NegativePercent": 100 * np.mean(column < 0),
                         "ZeroPercent": 100 * np.mean(column == 0),
                         "PositivePercent": 100 * np.mean(column > 0),
                         "P10Error": np.quantile(column, 0.10), "P90Error": np.quantile(column, 0.90)})
    return calibration, pd.DataFrame(rows)


def segment_summary(frame):
    actual = frame["Demand"].to_numpy(dtype=float)
    predicted = frame["P50"].to_numpy(dtype=float)
    error = np.abs(actual - predicted)
    positive = actual > 0
    total = actual.sum()
    return {
        "Observations": len(actual), "ActualZeroPercent": 100 * np.mean(actual == 0),
        "ActualMean": actual.mean(), "ActualP99": np.quantile(actual, 0.99),
        "P50ZeroPercent": 100 * np.mean(np.isclose(predicted, 0, atol=1e-8, rtol=0)),
        "P50Mean": predicted.mean(), "P50P99": np.quantile(predicted, 0.99),
        "P50Max": predicted.max(), "MAE": error.mean(),
        "RMSE": np.sqrt(np.mean((actual - predicted) ** 2)),
        "WAPEPercent": 100 * error.sum() / total if total else np.nan,
        "PositiveActualMAE": error[positive].mean() if positive.any() else np.nan,
        "CoveragePercent": 100 * np.mean((actual >= frame["P10"]) & (actual <= frame["P90"])),
        "MeanIntervalWidth": (frame["P90"] - frame["P10"]).mean(),
    }


def diagnose(percent=2, output_dir=OUTPUT_DIR):
    summary = json.loads((FEATURE_DIR / "feature_validation.json").read_text(encoding="utf-8"))
    folds = make_folds(summary["last_date"])
    fold = folds[0]
    first = folds[-1]["Origin"] - pd.Timedelta(days=60 + 84 * 4)
    path = FEATURE_DIR / "forecasting_features.csv"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Inspecting historical seasonal residuals.", flush=True)
    calibration, residuals = residual_diagnostics(path, fold["Origin"], percent)
    with TemporaryDirectory(prefix=".diagnostic-", dir=output_dir) as temporary:
        print("Reproducing the first full-data fold model.", flush=True)
        training = train_disk_models(path, fold["Origin"], temporary, first_origin=first, **FULL_CONFIG)
        bundle = load_lightgbm(temporary)
        counts = {fold["Fold"]: defaultdict(int)}
        frames = []
        print("Scoring a deterministic diagnostic sample.", flush=True)
        for batch in evaluation_batches(path, [fold], counts, series_percent=percent):
            seasonal = seasonal_quantiles(batch["SeasonalP50"], batch["LeadDay"], batch["RecordOrigin"],
                                          fold["Origin"], calibration)
            lightgbm, _ = predict_lightgbm(batch, bundle=bundle)
            for name, values in (("SeasonalNaive", seasonal), ("LightGBM", lightgbm.to_numpy())):
                part = batch[["RecordOrigin", "StoreID", "ProductCategory", "Demand", "LeadDay"]].copy()
                part[["P10", "P50", "P90"]] = values
                part["Model"] = name
                frames.append(part)
    sample = pd.concat(frames, ignore_index=True)
    results = []
    for horizon in (14, 30):
        selected = sample.loc[sample["LeadDay"] <= horizon]
        for level, keys in (("origin", ["Model", "RecordOrigin"]),
                            ("store", ["Model", "RecordOrigin", "StoreID"]),
                            ("category", ["Model", "RecordOrigin", "ProductCategory"])):
            for key, group in selected.groupby(keys, observed=True):
                row = dict(zip(keys, key))
                row.update(Horizon=horizon, GroupLevel=level, **segment_summary(group))
                results.append(row)
    pd.DataFrame(results).to_csv(output_dir / "forecast_segments.csv", index=False, na_rep="undefined")
    residuals.to_csv(output_dir / "seasonal_residuals.csv", index=False)
    report = {"Fold": fold["Fold"], "Origin": str(fold["Origin"].date()),
              "DiagnosticSeriesPercent": percent, "Training": training,
              "ResidualCalibration": "sampled historical windows by lead and record origin",
              "Model": "reproduced full-data fold with existing settings",
              "Note": "Diagnostics use the existing retrospective synthetic data."}
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Diagnostics saved to {output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect sparse forecasts in the first historical fold.")
    parser.add_argument("--series-percent", type=float, default=2)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    diagnose(args.series_percent, args.output_dir)
