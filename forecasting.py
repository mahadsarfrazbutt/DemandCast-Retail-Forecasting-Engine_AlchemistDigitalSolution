"""Export direct multi-day forecasts for both models in bounded batches."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from features import FEATURE_DIR, PROJECT_DIR, SERIES_KEYS
from train_models import (
    MODEL_DIR, WEEK, iter_daily_series, lightgbm_snapshot_batch, load_lightgbm,
    predict_lightgbm, repeat_seasonal_week, seasonal_quantiles,
)


OUTPUT_DIR = PROJECT_DIR / "outputs" / "forecasts"
BATCH_SERIES = 500
OUTPUT_COLUMNS = ["ForecastDate", "ForecastOrigin", "LeadDay", "StoreID", "StockCode",
                  "ProductCategory", "RecordOrigin", "IsSyntheticTransaction",
                  "ForecastHorizon", "P10", "P50", "P90", "ModelName"]


def forecast_batches(feature_path, origin, counts):
    """Read only the historical window needed for origin-relative features."""
    identities, histories = [], []

    def make_batch():
        matrix = np.asarray(histories)
        frame = lightgbm_snapshot_batch(identities, matrix, origin)
        frame["IsSyntheticTransaction"] = np.repeat(
            [identity["IsSyntheticTransaction"] for identity in identities], 30)
        frame["SeasonalP50"] = repeat_seasonal_week(matrix[:, -WEEK:], 30).reshape(-1)
        return frame

    for history in iter_daily_series(feature_path, origin - pd.Timedelta(days=27), origin,
                                     include_keys=True):
        dates = history["Date"].to_numpy(dtype="datetime64[D]")
        if dates[-1] != np.datetime64(origin.date(), "D"):
            counts["MissingOriginDay"] += 1
            continue
        if len(dates) < WEEK:
            counts["ShortHistory"] += 1
            continue
        values = history["DailyDemand"].to_numpy(dtype=float)
        if (len(dates) > 28 or np.any(np.diff(dates) != np.timedelta64(1, "D")) or
                not np.isfinite(values).all() or (values < 0).any()):
            raise ValueError("Invalid historical series.")
        snapshot = np.full(28, np.nan)
        snapshot[-len(values):] = values
        identities.append(history[SERIES_KEYS].iloc[0].to_dict())
        histories.append(snapshot)
        counts["ForecastSeries"] += 1
        if len(histories) >= BATCH_SERIES:
            yield make_batch()
            identities, histories = [], []
    if histories:
        yield make_batch()


def export_forecasts(origin=None, output_dir=OUTPUT_DIR, model_dir=MODEL_DIR, feature_dir=FEATURE_DIR):
    feature_dir, model_dir, output_dir = Path(feature_dir), Path(model_dir), Path(output_dir)
    summary = json.loads((feature_dir / "feature_validation.json").read_text(encoding="utf-8"))
    latest = pd.Timestamp(summary["last_date"]).normalize()
    origin = latest if origin is None else pd.Timestamp(origin).normalize()
    if origin > latest:
        raise ValueError("Forecast origin is later than the latest validated feature date.")
    bundle = load_lightgbm(model_dir)
    metadata = bundle[0]
    calibration = json.loads((model_dir / "seasonal_naive.json").read_text(encoding="utf-8"))
    if pd.Timestamp(metadata["TrainingCutoff"]) > origin or pd.Timestamp(calibration["Cutoff"]) > origin:
        raise ValueError("Saved models or calibration contain information after the forecast origin.")
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {"ForecastSeries": 0, "ShortHistory": 0, "MissingOriginDay": 0,
              "RawCrossedRows": 0, "RawNegativeValues": 0, "MaxRawCrossing": 0.0,
              "UnseenProductSeries": 0}
    written = {14: 0, 30: 0}
    vocabulary = set(metadata["Categories"]["StockCode"])
    with TemporaryDirectory(prefix=".forecast-", dir=output_dir) as temporary:
        staging = Path(temporary)
        for frame in forecast_batches(feature_dir / "forecasting_features.csv", origin, counts):
            predicted, diagnostics = predict_lightgbm(frame, bundle=bundle)
            counts["RawCrossedRows"] += diagnostics["CrossedRows"]
            counts["RawNegativeValues"] += diagnostics["NegativeValues"]
            counts["MaxRawCrossing"] = max(counts["MaxRawCrossing"], diagnostics["MaxCrossing"])
            counts["UnseenProductSeries"] += int(
                (~frame["StockCode"].isin(vocabulary) & frame["LeadDay"].eq(1)).sum())
            seasonal = seasonal_quantiles(frame["SeasonalP50"], frame["LeadDay"], frame["RecordOrigin"],
                                          origin, calibration)
            base = frame.rename(columns={"TargetDate": "ForecastDate"}).copy()
            for model, values in (("SeasonalNaive", seasonal), ("LightGBM", predicted.to_numpy())):
                if values.shape != (len(base), 3) or not np.isfinite(values).all():
                    raise ValueError("Invalid forecast shape or nonfinite predictions.")
                if ((values[:, 0] < 0) | (values[:, 0] > values[:, 1]) |
                        (values[:, 1] > values[:, 2])).any():
                    raise ValueError("Forecast intervals must be nonnegative and ordered.")
                result = base.copy()
                result[["P10", "P50", "P90"]] = values
                result["ModelName"] = model
                for horizon in (14, 30):
                    selected = result.loc[result["LeadDay"] <= horizon].copy()
                    selected["ForecastHorizon"] = horizon
                    path = staging / f"forecast_{horizon}_day.csv"
                    selected[OUTPUT_COLUMNS].to_csv(path, mode="w" if written[horizon] == 0 else "a",
                                                    header=written[horizon] == 0, index=False,
                                                    date_format="%Y-%m-%d")
                    written[horizon] += len(selected)
        if not counts["ForecastSeries"]:
            raise ValueError("No eligible series at the forecast origin.")
        for horizon in (14, 30):
            if written[horizon] != counts["ForecastSeries"] * horizon * 2:
                raise ValueError("Unexpected forecast row count.")
        report = {"ForecastOrigin": str(origin.date()), "LightGBMTrainingCutoff": metadata["TrainingCutoff"],
                  "SeasonalCalibrationCutoff": calibration["Cutoff"], "SeriesPercentTrained": metadata["SeriesPercent"],
                  "Strategy": "direct_origin_snapshot", "RowsWritten": written, **counts}
        (staging / "forecast_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for name in ("forecast_14_day.csv", "forecast_30_day.csv", "forecast_summary.json"):
            (staging / name).replace(output_dir / name)
    return report


def main():
    parser = argparse.ArgumentParser(description="Export 14-day and 30-day retail forecasts.")
    parser.add_argument("--origin", help="Last observed date, YYYY-MM-DD")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    print(json.dumps(export_forecasts(args.origin, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
