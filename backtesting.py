"""Expanding-window backtests for the weekly baseline and global LightGBM."""

import argparse
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from features import FEATURE_DIR, PROJECT_DIR
from train_models import (
    WEEK, direct_examples, iter_daily_series, load_lightgbm, predict_lightgbm,
    seasonal_error_window, seasonal_quantiles, summarize_seasonal_errors, train_lightgbm, training_origin_dates,
)


OUTPUT_DIR = PROJECT_DIR / "outputs" / "backtesting"
STAT_COLUMNS = ["Observations", "ActualDemand", "AbsoluteError", "SquaredError",
                "Covered", "IntervalWidth"]
BATCH_SERIES = 500


def make_folds(cutoff, n_folds=3):
    """Use the last 90 days as three consecutive 30-day validation windows."""
    cutoff = pd.Timestamp(cutoff).normalize()
    folds = []
    if n_folds not in (1, 2, 3):
        raise ValueError("Use one to three folds.")
    for number, days in enumerate(range(n_folds * 30, 0, -30), start=1):
        origin = cutoff - pd.Timedelta(days=days)
        folds.append({"Fold": number, "Origin": origin, "ValidationStart": origin + pd.Timedelta(days=1),
                      "ValidationEnd": origin + pd.Timedelta(days=30)})
    for index, fold in enumerate(folds):
        if fold["Origin"] >= fold["ValidationStart"]:
            raise ValueError("Training and validation overlap.")
        if index and folds[index - 1]["ValidationEnd"] > fold["Origin"]:
            raise ValueError("Validation windows overlap.")
    return folds


def calibrate_folds(folds, feature_path, series_percent=100):
    """Collect historical residuals in one pass and select past windows per fold."""
    origins_by_fold = {
        fold["Fold"]: [fold["Origin"] - pd.Timedelta(days=d) for d in (90, 60, 30)]
        for fold in folds
    }
    origins = sorted({origin for values in origins_by_fold.values() for origin in values})
    errors = {origin: defaultdict(list) for origin in origins}
    series = iter_daily_series(feature_path, origins[0] - pd.Timedelta(days=6), folds[-1]["Origin"],
                               series_percent=series_percent)
    for item in series:
        dates = item["Date"].to_numpy(dtype="datetime64[D]")
        values = item["DailyDemand"].to_numpy(dtype="float64")
        record_origin = item["RecordOrigin"].iloc[0]
        for origin in origins:
            error = seasonal_error_window(dates, values, origin, 30)
            if error is not None:
                errors[origin][record_origin].append(error)
    calibrations = {}
    for fold in folds:
        selected = defaultdict(list)
        for origin in origins_by_fold[fold["Fold"]]:
            for record_origin, windows in errors[origin].items():
                selected[record_origin].extend(windows)
        calibrations[fold["Fold"]] = summarize_seasonal_errors(
            selected, origins_by_fold[fold["Fold"]], fold["Origin"], 30)
    return calibrations


def metric_statistics(frame, predictions, horizon):
    """Return additive statistics for every requested reporting level."""
    if predictions.shape != (len(frame), 3) or not np.isfinite(predictions).all():
        raise ValueError("Missing, infinite or incorrectly shaped predictions.")
    if ((predictions[:, 0] < 0) | (predictions[:, 0] > predictions[:, 1]) |
            (predictions[:, 1] > predictions[:, 2])).any():
        raise ValueError("Invalid prediction interval.")
    mask = frame["LeadDay"].to_numpy() <= horizon
    actual = frame.loc[mask, "Demand"].to_numpy(dtype=float)
    if not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("Invalid actual demand.")
    p10, p50, p90 = predictions[mask].T
    values = frame.loc[mask, ["RecordOrigin", "StoreID", "ProductCategory"]].copy()
    values["Observations"] = 1
    values["ActualDemand"] = actual
    values["AbsoluteError"] = np.abs(actual - p50)
    values["SquaredError"] = (actual - p50) ** 2
    values["Covered"] = ((actual >= p10) & (actual <= p90)).astype("int64")
    values["IntervalWidth"] = p90 - p10
    results = []
    for level, keys in (("overall", ["RecordOrigin"]), ("store", ["RecordOrigin", "StoreID"]),
                        ("category", ["RecordOrigin", "ProductCategory"]),
                        ("store_category", ["RecordOrigin", "StoreID", "ProductCategory"])):
        grouped = values.groupby(keys, observed=True, as_index=False)[STAT_COLUMNS].sum()
        grouped["GroupLevel"] = level
        for key in ("StoreID", "ProductCategory"):
            if key not in grouped:
                grouped[key] = ""
        results.append(grouped)
    return pd.concat(results, ignore_index=True)


def finish_metrics(stats):
    """Calculate metrics after summing sufficient statistics, including zero WAPE."""
    result = stats.copy()
    result["MAE"] = result["AbsoluteError"] / result["Observations"]
    result["RMSE"] = np.sqrt(result["SquaredError"] / result["Observations"])
    result["WAPEPercent"] = 100 * result["AbsoluteError"] / result["ActualDemand"].replace(0, np.nan)
    result["CoveragePercent"] = 100 * result["Covered"] / result["Observations"]
    result["MeanIntervalWidth"] = result["IntervalWidth"] / result["Observations"]
    return result.drop(columns=["AbsoluteError", "SquaredError", "Covered", "IntervalWidth"])


def evaluation_batches(feature_path, folds, counts, series_percent=100, demand_segments=False):
    """Build origin-anchored examples for all folds in one streaming pass."""
    first = folds[0]["Origin"] - pd.Timedelta(days=27)
    last = folds[-1]["ValidationEnd"]
    frames = []
    series_in_batch = 0
    for series in iter_daily_series(feature_path, first, last, series_percent=series_percent, include_keys=True):
        first_date = pd.Timestamp(series["Date"].iloc[0])
        last_date = pd.Timestamp(series["Date"].iloc[-1])
        eligible = []
        weeks = []
        frequency_groups = []
        demand = series["DailyDemand"].to_numpy(dtype=float)
        for fold in folds:
            origin = fold["Origin"]
            count = counts[fold["Fold"]]
            if first_date > origin:
                count["NotActiveAtOrigin"] += 1
            elif first_date > origin - pd.Timedelta(days=WEEK - 1):
                count["ShortHistory"] += 1
            elif last_date < fold["ValidationEnd"]:
                count["IncompleteWindow"] += 1
            else:
                position = (origin - first_date).days
                weeks.append(np.resize(demand[position - WEEK + 1:position + 1], 30))
                if demand_segments:
                    recent = demand[max(0, position - 27):position + 1]
                    rate = np.mean(recent > 0)
                    label = ("no_recent_sales" if rate == 0 else "up_to_15pct" if rate <= 0.15
                             else "15_to_50pct" if rate <= 0.5 else "over_50pct")
                    frequency_groups.extend([label] * 30)
                eligible.append(origin)
                count["EligibleSeries"] += 1
        if eligible:
            frame = direct_examples(series, eligible)
            if frame is None or len(frame) != 30 * len(eligible):
                raise ValueError("Unexpected evaluation horizon length.")
            frame["SeasonalP50"] = np.concatenate(weeks)
            if demand_segments:
                frame["DemandFrequency"] = frequency_groups
            frames.append(frame)
            series_in_batch += 1
        if series_in_batch >= BATCH_SERIES:
            yield pd.concat(frames, ignore_index=True)
            frames, series_in_batch = [], 0
    if frames:
        yield pd.concat(frames, ignore_index=True)


def demand_segment_statistics(frame, predictions, horizon):
    """Summarize historical frequency groups and observed zero/positive days."""
    mask = frame["LeadDay"].to_numpy() <= horizon
    selected = frame.loc[mask]
    actual = selected["Demand"].to_numpy(dtype=float)
    p10, p50, p90 = predictions[mask].T
    values = selected[["RecordOrigin", "DemandFrequency"]].copy()
    values["ActualBucket"] = np.where(actual > 0, "positive", "zero")
    values["Observations"] = 1
    values["ActualDemand"] = actual
    values["AbsoluteError"] = np.abs(actual - p50)
    values["SquaredError"] = (actual - p50) ** 2
    values["Covered"] = ((actual >= p10) & (actual <= p90)).astype("int64")
    values["IntervalWidth"] = p90 - p10
    results = []
    for key in ("DemandFrequency", "ActualBucket"):
        grouped = values.groupby(["RecordOrigin", key], observed=True, as_index=False)[STAT_COLUMNS].sum()
        grouped["SegmentType"] = key
        grouped["Segment"] = grouped[key]
        results.append(grouped.drop(columns=key))
    return pd.concat(results, ignore_index=True)


def run_backtest(cutoff, output_dir=OUTPUT_DIR, series_percent=2, training_origins=18,
                 n_folds=3, evaluation_percent=100, feature_path=None, disk_config=None, monitor=None,
                 disk_first_origin=None, demand_segments=False):
    folds = make_folds(cutoff, n_folds)
    first_training_origin = training_origin_dates(folds[-1]["Origin"], training_origins)[0]
    feature_path = feature_path if feature_path is not None else FEATURE_DIR / "forecasting_features.csv"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {fold["Fold"]: defaultdict(int) for fold in folds}
    with TemporaryDirectory(prefix=".backtest-", dir=output_dir) as temporary:
        staging = Path(temporary)
        bundles = {}
        for fold in folds:
            print(f"Training fold {fold['Fold']} through {fold['Origin'].date()}...", flush=True)
            model_dir = staging / f"fold-{fold['Fold']}"
            with monitor.stage(f"fold_{fold['Fold']}_training") if monitor else nullcontext():
                if disk_config is None:
                    report = train_lightgbm(fold["Origin"], series_percent, training_origins, model_dir=model_dir,
                                            first_training_origin=first_training_origin)
                else:
                    from disk_training import train_disk_models
                    disk_first = disk_first_origin or (folds[-1]["Origin"] - pd.Timedelta(days=60) -
                                  pd.Timedelta(days=disk_config.get("origin_spacing", 84) *
                                               (disk_config.get("origin_count", 5) - 1)))
                    report = train_disk_models(feature_path, fold["Origin"], model_dir,
                                               first_origin=disk_first, **disk_config)
            bundles[fold["Fold"]] = load_lightgbm(model_dir)
            counts[fold["Fold"]].update({"TrainingRows": report["TrainingRows"],
                                         "InnerValidationRows": report["ValidationRows"]})
            if disk_config is not None:
                counts[fold["Fold"]].update(DiskTrainingOrigins=report["TrainingOrigins"],
                                           DiskFirstOrigin=report["FirstTrainingOrigin"],
                                           DiskLastOrigin=report["LastTrainingOrigin"])
        calibrations = calibrate_folds(folds, feature_path, evaluation_percent)
        statistics = []
        segment_stats = []
        for batch in evaluation_batches(feature_path, folds, counts, evaluation_percent, demand_segments):
            for fold in folds:
                number = fold["Fold"]
                frame = batch.loc[batch["ForecastOrigin"].eq(fold["Origin"])].reset_index(drop=True)
                if frame.empty:
                    continue
                if not frame.groupby(["StoreID", "StockCode", "RecordOrigin"], observed=True).size().eq(30).all():
                    raise ValueError("Incomplete 30-day evaluation series.")
                seasonal = seasonal_quantiles(frame["SeasonalP50"], frame["LeadDay"], frame["RecordOrigin"],
                                              fold["Origin"], calibrations[number])
                predicted, diagnostic = predict_lightgbm(frame, bundle=bundles[number])
                counts[number]["RawCrossedRows"] += diagnostic["CrossedRows"]
                counts[number]["RawNegativeValues"] += diagnostic["NegativeValues"]
                counts[number]["MaxRawCrossing"] = max(counts[number]["MaxRawCrossing"],
                                                        diagnostic["MaxCrossing"])
                vocabulary = bundles[number][0]["Categories"]["StockCode"]
                counts[number]["UnseenProductRows"] += int((~frame["StockCode"].isin(vocabulary)).sum())
                for model, values in (("SeasonalNaive", seasonal), ("LightGBM", predicted.to_numpy())):
                    for horizon in (14, 30):
                        stats = metric_statistics(frame, values, horizon)
                        stats["Fold"], stats["Model"], stats["Horizon"] = number, model, horizon
                        statistics.append(stats)
                        if demand_segments:
                            segments = demand_segment_statistics(frame, values, horizon)
                            segments["Fold"], segments["Model"], segments["Horizon"] = number, model, horizon
                            segment_stats.append(segments)
        if not statistics:
            raise ValueError("No eligible evaluation observations.")
        keys = ["Fold", "Model", "Horizon", "RecordOrigin", "GroupLevel", "StoreID", "ProductCategory"]
        stats = (pd.concat(statistics, ignore_index=True)
                 .groupby(keys, observed=True, dropna=False, as_index=False)[STAT_COLUMNS].sum())
        for fold in folds:
            number = fold["Fold"]
            for model in ("SeasonalNaive", "LightGBM"):
                for horizon in (14, 30):
                    n = stats.loc[(stats["Fold"] == number) & (stats["Model"] == model) &
                                  (stats["Horizon"] == horizon) & (stats["GroupLevel"] == "overall"),
                                  "Observations"].sum()
                    if n != counts[number]["EligibleSeries"] * horizon:
                        raise ValueError("Model evaluation dates or counts differ.")
        finish_metrics(stats).sort_values(keys).to_csv(staging / "metrics_by_group.csv", index=False,
                                                        na_rep="undefined")
        if demand_segments:
            segment_keys = ["Fold", "Model", "Horizon", "RecordOrigin", "SegmentType", "Segment"]
            segments = (pd.concat(segment_stats, ignore_index=True)
                        .groupby(segment_keys, as_index=False, observed=True)[STAT_COLUMNS].sum())
            finish_metrics(segments).sort_values(segment_keys).to_csv(
                staging / "demand_segments.csv", index=False, na_rep="undefined")
        overall = stats.loc[stats["GroupLevel"].eq("overall")].drop(columns=["Fold", "StoreID",
                                                                            "ProductCategory", "GroupLevel"])
        # Include a clearly labeled pooled scenario alongside separate origin results.
        pooled = overall.copy()
        pooled["RecordOrigin"] = "all_origins"
        overall = (pd.concat([overall, pooled], ignore_index=True)
                   .groupby(["Model", "Horizon", "RecordOrigin"], as_index=False)[STAT_COLUMNS].sum())
        finish_metrics(overall).to_csv(staging / "model_comparison.csv", index=False, na_rep="undefined")
        fold_rows = []
        for fold in folds:
            number = fold["Fold"]
            row = {key: str(value.date()) if isinstance(value, pd.Timestamp) else value
                   for key, value in fold.items()}
            row.update(counts[number])
            dates = training_origin_dates(fold["Origin"], training_origins, first_training_origin)
            row.update(SeriesPercent=series_percent, TrainingOrigins=len(dates),
                       FirstTrainingOrigin=str(dates[0].date()), LastTrainingOrigin=str(dates[-1].date()),
                       SeasonalCalibrationWindows=calibrations[number]["Windows"])
            if disk_config is not None:
                row.update(SeriesPercent=disk_config.get("series_percent", 100),
                           EvaluationPercent=evaluation_percent,
                           TrainingOrigins=counts[number]["DiskTrainingOrigins"],
                           FirstTrainingOrigin=counts[number]["DiskFirstOrigin"],
                           LastTrainingOrigin=counts[number]["DiskLastOrigin"])
            fold_rows.append(row)
        pd.DataFrame(fold_rows).to_csv(staging / "folds.csv", index=False)
        names = ["metrics_by_group.csv", "model_comparison.csv", "folds.csv"]
        if demand_segments:
            names.append("demand_segments.csv")
        for name in names:
            (staging / name).replace(output_dir / name)
    print(f"Backtesting reports saved to {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run chronological retail backtesting.")
    parser.add_argument("--cutoff", help="Last validation date, YYYY-MM-DD")
    parser.add_argument("--series-percent", type=float, default=100, help="LightGBM training series percentage")
    parser.add_argument("--training-origins", type=int, default=5)
    parser.add_argument("--origin-spacing", type=int, default=84, help="Days between training origins")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    cutoff = args.cutoff or json.loads((FEATURE_DIR / "feature_validation.json").read_text(encoding="utf-8"))["last_date"]
    config = {"series_percent": args.series_percent, "origin_count": args.training_origins,
              "origin_spacing": args.origin_spacing, "max_rounds": args.rounds}
    run_backtest(cutoff, args.output_dir, disk_config=config)


if __name__ == "__main__":
    main()
