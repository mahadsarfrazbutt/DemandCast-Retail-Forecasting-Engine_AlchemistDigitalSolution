"""Compare causal reports to the preserved original backtest."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import PROJECT_DIR


METRICS = ["Observations", "ActualDemand", "MAE", "RMSE", "WAPEPercent",
           "CoveragePercent", "MeanIntervalWidth"]
GROUP_KEYS = ["Fold", "Model", "Horizon", "RecordOrigin", "GroupLevel", "StoreID", "ProductCategory"]
SUMMARY_KEYS = ["Model", "Horizon", "RecordOrigin"]


def compare_files(original, causal, keys):
    """Keep unmatched groups and undefined metrics visible."""
    types = {key: "string" for key in ("StoreID", "ProductCategory") if key in keys}
    before = pd.read_csv(original, dtype=types, keep_default_na=False)
    after = pd.read_csv(causal, dtype=types, keep_default_na=False)
    for frame in (before, after):
        if frame.duplicated(keys).any():
            raise ValueError("Duplicate report keys.")
        for metric in METRICS:
            frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    result = before[keys + METRICS].merge(after[keys + METRICS], on=keys, how="outer",
                                          suffixes=("_Original", "_Causal"), indicator=True,
                                          validate="one_to_one")
    result = result.rename(columns={"_merge": "MatchStatus"})
    for metric in METRICS:
        result[f"{metric}_Change"] = result[f"{metric}_Causal"] - result[f"{metric}_Original"]
    return result


def compare_reports(causal_dir, original_dir=PROJECT_DIR / "outputs/backtesting"):
    causal_dir, original_dir = Path(causal_dir), Path(original_dir)
    outputs = [causal_dir / "comparison_to_original.csv", causal_dir / "comparison_summary.csv"]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Comparison outputs already exist.")
    old_folds = pd.read_csv(original_dir / "folds.csv")
    new_folds = pd.read_csv(causal_dir / "folds.csv")
    dates = ["Fold", "Origin", "ValidationStart", "ValidationEnd"]
    if not old_folds[dates].sort_values("Fold").reset_index(drop=True).equals(
            new_folds[dates].sort_values("Fold").reset_index(drop=True)):
        raise ValueError("Original and causal evaluation dates differ.")
    detailed = compare_files(original_dir / "metrics_by_group.csv", causal_dir / "metrics_by_group.csv", GROUP_KEYS)
    summary = compare_files(original_dir / "model_comparison.csv", causal_dir / "model_comparison.csv", SUMMARY_KEYS)
    detailed.to_csv(outputs[0], index=False, na_rep="undefined")
    summary.to_csv(outputs[1], index=False, na_rep="undefined")
    return summary


def summarize_segments(causal_dir):
    """Pool segment metrics using observation counts, preserving zero-demand WAPE."""
    causal_dir = Path(causal_dir)
    destination = causal_dir / "demand_segment_summary.csv"
    if destination.exists():
        raise FileExistsError(destination)
    data = pd.read_csv(causal_dir / "demand_segments.csv", keep_default_na=False)
    data["AbsoluteError"] = data["MAE"] * data["Observations"]
    data["SquaredError"] = data["RMSE"] ** 2 * data["Observations"]
    data["Covered"] = data["CoveragePercent"] / 100 * data["Observations"]
    data["Width"] = data["MeanIntervalWidth"] * data["Observations"]
    pooled = data.copy()
    pooled["RecordOrigin"] = "all_origins"
    keys = ["Model", "Horizon", "RecordOrigin", "SegmentType", "Segment"]
    sums = (pd.concat([data, pooled], ignore_index=True)
            .groupby(keys, as_index=False)[["Observations", "ActualDemand", "AbsoluteError",
                                            "SquaredError", "Covered", "Width"]].sum())
    sums["MAE"] = sums["AbsoluteError"] / sums["Observations"]
    sums["RMSE"] = np.sqrt(sums["SquaredError"] / sums["Observations"])
    sums["WAPEPercent"] = 100 * sums["AbsoluteError"] / sums["ActualDemand"].replace(0, np.nan)
    sums["CoveragePercent"] = 100 * sums["Covered"] / sums["Observations"]
    sums["MeanIntervalWidth"] = sums["Width"] / sums["Observations"]
    sums.drop(columns=["AbsoluteError", "SquaredError", "Covered", "Width"]).to_csv(
        destination, index=False, na_rep="undefined")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--causal-dir", type=Path, default=PROJECT_DIR / "outputs/causal_backtesting")
    args = parser.parse_args()
    print(compare_reports(args.causal_dir).to_string(index=False))
    summarize_segments(args.causal_dir)
