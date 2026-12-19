"""Opt-in backtesting using the prepared cutoff-specific data sources."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from backtesting import make_folds, run_backtest
from features import FEATURE_DIR, PROJECT_DIR
from prepare_fold_data import FOLD_DIR, FoldDailySource
from run_pipeline import FULL_CONFIG


def combine_comparisons(metrics):
    """Pool fold metrics using observation counts and error sums."""
    overall = metrics.loc[metrics["GroupLevel"].eq("overall")].copy()
    overall["AbsoluteError"] = overall["MAE"] * overall["Observations"]
    overall["SquaredError"] = overall["RMSE"] ** 2 * overall["Observations"]
    overall["Covered"] = overall["CoveragePercent"] / 100 * overall["Observations"]
    overall["Width"] = overall["MeanIntervalWidth"] * overall["Observations"]
    pooled = overall.copy()
    pooled["RecordOrigin"] = "all_origins"
    sums = (pd.concat([overall, pooled], ignore_index=True)
            .groupby(["Model", "Horizon", "RecordOrigin"], as_index=False)
            [["Observations", "ActualDemand", "AbsoluteError", "SquaredError", "Covered", "Width"]].sum())
    sums["MAE"] = sums["AbsoluteError"] / sums["Observations"]
    sums["RMSE"] = np.sqrt(sums["SquaredError"] / sums["Observations"])
    sums["WAPEPercent"] = 100 * sums["AbsoluteError"] / sums["ActualDemand"].replace(0, np.nan)
    sums["CoveragePercent"] = 100 * sums["Covered"] / sums["Observations"]
    sums["MeanIntervalWidth"] = sums["Width"] / sums["Observations"]
    return sums.drop(columns=["AbsoluteError", "SquaredError", "Covered", "Width"])


def run_causal_backtest(cutoff, output_dir, fold_root=FOLD_DIR, config=None):
    """Use a separately fitted source for each chronological fold."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Choose a new output directory for the causal backtest.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    folds = make_folds(cutoff)
    config = FULL_CONFIG if config is None else config
    first_origin = folds[-1]["Origin"] - pd.Timedelta(
        days=60 + config["origin_spacing"] * (config["origin_count"] - 1))
    metrics, dates, segments = [], [], []
    with TemporaryDirectory(prefix=".causal-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        for fold in folds:
            directory = Path(fold_root) / str(fold["Origin"].date())
            source = FoldDailySource(directory, FEATURE_DIR / "forecasting_features.csv")
            manifest = source.manifest
            if (pd.Timestamp(manifest["TrainingCutoff"]) != fold["Origin"] or
                    pd.Timestamp(manifest["ValidationEnd"]) != fold["ValidationEnd"]):
                raise ValueError("Fold data dates do not match the backtest.")
            fold_output = staging / f"fold-{fold['Fold']}"
            run_backtest(fold["ValidationEnd"], fold_output, n_folds=1, feature_path=source,
                         disk_config=config, disk_first_origin=first_origin, demand_segments=True)
            result = pd.read_csv(fold_output / "metrics_by_group.csv",
                                 dtype={"StoreID": "string"}, keep_default_na=False)
            result["Fold"] = fold["Fold"]
            metrics.append(result)
            segment = pd.read_csv(fold_output / "demand_segments.csv", keep_default_na=False)
            segment["Fold"] = fold["Fold"]
            segments.append(segment)
            detail = pd.read_csv(fold_output / "folds.csv")
            detail["Fold"] = fold["Fold"]
            dates.append(detail)
        combined = pd.concat(metrics, ignore_index=True)
        # Undefined WAPE values are preserved in the detailed report.
        combined.to_csv(staging / "metrics_by_group.csv", index=False, na_rep="undefined")
        combine_comparisons(combined).to_csv(staging / "model_comparison.csv", index=False, na_rep="undefined")
        pd.concat(dates, ignore_index=True).to_csv(staging / "folds.csv", index=False)
        pd.concat(segments, ignore_index=True).to_csv(staging / "demand_segments.csv", index=False)
        # Publish only the combined reports.
        reports = staging / "reports"
        reports.mkdir()
        for name in ("metrics_by_group.csv", "model_comparison.csv", "folds.csv", "demand_segments.csv"):
            (staging / name).replace(reports / name)
        reports.replace(output_dir)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the opt-in fold-specific backtest.")
    parser.add_argument("--cutoff", default="2011-12-09")
    parser.add_argument("--fold-root", type=Path, default=FOLD_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs/causal_backtesting")
    args = parser.parse_args()
    print(run_causal_backtest(args.cutoff, args.output_dir, args.fold_root))
