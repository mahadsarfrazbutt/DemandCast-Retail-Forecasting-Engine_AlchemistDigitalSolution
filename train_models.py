"""Seasonal Naive forecasts and past-only rolling-origin interval calibration."""

import argparse
import inspect
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from features import FEATURE_DIR, PROJECT_DIR, SERIES_KEYS


MODEL_DIR = PROJECT_DIR / "models"
WEEK = 7
LIGHTGBM_FEATURES = ["StoreID", "StockCode", "ProductCategory", "RecordOrigin", "LeadDay",
                     "DayOfWeek", "Month", "DayOfMonth", "IsWeekend", "DemandLag7",
                     "DemandLag14", "DemandLag28", "RollingMean7", "RollingMean28"]
CATEGORICAL_FEATURES = ["StoreID", "StockCode", "ProductCategory", "RecordOrigin"]
MAX_EXAMPLE_ROWS = 2_000_000
LIGHTGBM_CONFIG = {
    "n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15, "max_depth": 6,
    "min_child_samples": 30, "subsample": 0.8, "subsample_freq": 1,
    "colsample_bytree": 0.8, "n_jobs": 2, "random_state": 42, "verbosity": -1,
}


def seasonal_values(history, origin, horizon):
    """Repeat the last observed week, using only demand through origin."""
    if not isinstance(horizon, int) or not 1 <= horizon <= 30:
        raise ValueError("Horizon must be an integer from 1 to 30.")
    origin = pd.Timestamp(origin).normalize()
    dates = pd.to_datetime(history["Date"]).dt.normalize()
    recent = history.loc[(dates > origin - pd.Timedelta(days=WEEK)) & (dates <= origin),
                         ["Date", "DailyDemand"]].copy()
    recent["Date"] = pd.to_datetime(recent["Date"]).dt.normalize()
    recent = recent.sort_values("Date")
    expected = pd.date_range(origin - pd.Timedelta(days=WEEK - 1), origin)
    if not pd.DatetimeIndex(recent["Date"]).equals(expected):
        raise ValueError("Seven consecutive observed days ending at the origin are required.")
    values = recent["DailyDemand"].to_numpy(dtype="float64")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Historical demand must be finite and nonnegative.")
    return repeat_seasonal_week(values, horizon)


def repeat_seasonal_week(week, horizon):
    """Repeat the last axis of a seven-day history without using future actuals."""
    week = np.asarray(week)
    if week.shape[-1] != WEEK or not 1 <= horizon <= 30:
        raise ValueError("A seven-day week and a horizon from 1 to 30 are required.")
    return np.take(week, np.arange(horizon) % WEEK, axis=-1)


def predict_seasonal_naive(history, origin, horizon, calibration, record_origin=None):
    """Return daily forecasts using lead-specific, past-only residual offsets."""
    origin = pd.Timestamp(origin).normalize()
    if pd.Timestamp(calibration["Cutoff"]) > origin:
        raise ValueError("Calibration contains information after the forecast origin.")
    central = seasonal_values(history, origin, horizon)
    if record_origin is None and "RecordOrigin" in history:
        origins = history["RecordOrigin"].dropna().unique()
        if len(origins) != 1:
            raise ValueError("Provide one record origin per forecast.")
        record_origin = origins[0]
    if record_origin is None:
        record_origin = "unspecified"
    values = seasonal_quantiles(central, np.arange(1, horizon + 1),
                                np.repeat(record_origin, horizon), origin, calibration)
    return pd.DataFrame({
        "ForecastOrigin": origin,
        "TargetDate": pd.date_range(origin + pd.Timedelta(days=1), periods=horizon),
        "LeadDay": np.arange(1, horizon + 1),
        "P10": values[:, 0], "P50": values[:, 1], "P90": values[:, 2],
    })


def seasonal_quantiles(central, leads, record_origins, origin, calibration):
    """Apply historical residual offsets to weekly forecasts in a batch."""
    if pd.Timestamp(calibration["Cutoff"]) > pd.Timestamp(origin):
        raise ValueError("Calibration contains information after the forecast origin.")
    central = np.asarray(central, dtype=float)
    leads = np.asarray(leads, dtype=int) - 1
    record_origins = np.asarray(record_origins)
    if not np.isfinite(central).all() or (central < 0).any() or (leads < 0).any():
        raise ValueError("Invalid seasonal forecast inputs.")
    lower, upper = np.empty(len(central)), np.empty(len(central))
    for record_origin in np.unique(record_origins):
        if record_origin not in calibration["Groups"]:
            raise ValueError("No calibration available for this record origin.")
        offsets = calibration["Groups"][record_origin]["Offsets"]
        mask = record_origins == record_origin
        if (leads[mask] >= len(offsets)).any():
            raise ValueError("Calibration does not cover the requested horizon.")
        lower[mask] = np.array([row["P10Error"] for row in offsets])[leads[mask]]
        upper[mask] = np.array([row["P90Error"] for row in offsets])[leads[mask]]
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("Invalid calibration offsets.")
    return np.column_stack([np.maximum(0, central + np.minimum(lower, 0)), central,
                            np.maximum(0, central + np.maximum(upper, 0))])


def calibrate_seasonal_naive(series_iterator, origins, cutoff, horizon=30):
    """Estimate residual quantiles from chronological, held-out windows.

    Each item is one daily series. Only complete windows ending by cutoff
    contribute. The baseline is fixed, so it needs no fitted parameters.
    """
    if not isinstance(horizon, int) or not 1 <= horizon <= 30:
        raise ValueError("Horizon must be an integer from 1 to 30.")
    cutoff = pd.Timestamp(cutoff).normalize()
    origins = sorted(pd.Timestamp(origin).normalize() for origin in origins)
    if not origins or len(set(origins)) != len(origins):
        raise ValueError("Provide distinct calibration origins.")
    if any(origin + pd.Timedelta(days=horizon) > cutoff for origin in origins):
        raise ValueError("Every calibration window must end by the cutoff.")
    errors = defaultdict(list)
    for series in series_iterator:
        if "RecordOrigin" in series:
            record_origins = series["RecordOrigin"].dropna().unique()
            if len(record_origins) != 1:
                raise ValueError("Each calibration series needs one record origin.")
            record_origin = record_origins[0]
        else:
            record_origin = "unspecified"
        dates = pd.to_datetime(series["Date"]).to_numpy(dtype="datetime64[D]")
        values = series["DailyDemand"].to_numpy(dtype="float64")
        if not len(dates):
            continue
        for origin in origins:
            error = seasonal_error_window(dates, values, origin, horizon)
            if error is not None:
                errors[record_origin].append(error)
    return summarize_seasonal_errors(errors, origins, cutoff, horizon)


def seasonal_error_window(dates, values, origin, horizon):
    """Calculate one held-out error vector from a consecutive daily series."""
    if np.any(np.diff(dates) != np.timedelta64(1, "D")):
        raise ValueError("Calibration series must have consecutive, unique dates.")
    position = int((np.datetime64(pd.Timestamp(origin).date(), "D") - dates[0]) / np.timedelta64(1, "D"))
    if position < WEEK - 1 or position + horizon >= len(values):
        return None
    week = values[position - WEEK + 1:position + 1]
    actual = values[position + 1:position + horizon + 1]
    if not np.isfinite(week).all() or not np.isfinite(actual).all() or (week < 0).any() or (actual < 0).any():
        raise ValueError("Calibration demand must be finite and nonnegative.")
    return actual - week[np.arange(horizon) % WEEK]


def summarize_seasonal_errors(errors, origins, cutoff, horizon):
    """Summarize only errors from windows ending on or before cutoff."""
    cutoff = pd.Timestamp(cutoff).normalize()
    origins = sorted(pd.Timestamp(origin).normalize() for origin in origins)
    if any(origin + pd.Timedelta(days=horizon) > cutoff for origin in origins):
        raise ValueError("Calibration window extends beyond cutoff.")
    if not errors:
        raise ValueError("No complete historical calibration windows.")
    groups = {}
    for record_origin, windows in errors.items():
        lower, upper = np.quantile(np.asarray(windows), [0.10, 0.90], axis=0)
        groups[record_origin] = {
            "Windows": len(windows),
            "Offsets": [{"LeadDay": lead + 1, "P10Error": float(lower[lead]),
                         "P90Error": float(upper[lead])} for lead in range(horizon)],
        }
    return {
        "Cutoff": str(cutoff.date()),
        "Origins": [str(origin.date()) for origin in origins],
        "Method": "pooled_signed_errors_by_lead_and_record_origin",
        "Windows": sum(len(windows) for windows in errors.values()),
        "Groups": groups,
    }


def iter_daily_series(path, first_day, last_day, series_percent=100, include_keys=False):
    """Read the grouped feature CSV in chunks, retaining only the needed dates."""
    if hasattr(path, "iter_series"):
        yield from path.iter_series(first_day, last_day, series_percent, include_keys)
        return
    columns = ["Date", "DailyDemand"] + SERIES_KEYS
    types = {key: "string" for key in SERIES_KEYS if key != "IsSyntheticTransaction"}
    types["DailyDemand"] = "float32"
    first_day, last_day = pd.Timestamp(first_day), pd.Timestamp(last_day)
    if not 0 < series_percent <= 100:
        raise ValueError("Series percent must be greater than zero and at most 100.")
    output_columns = ["Date", "DailyDemand"] + (SERIES_KEYS if include_keys else ["RecordOrigin"])
    carry = None
    for chunk in pd.read_csv(path, usecols=columns, dtype=types, chunksize=100_000):
        chunk["Date"] = pd.to_datetime(chunk["Date"], format="%Y-%m-%d")
        chunk = chunk.loc[chunk["Date"].between(first_day, last_day)]
        if series_percent < 100 and not chunk.empty:
            # The same series receives the same selection in every chunk.
            hashes = pd.util.hash_pandas_object(chunk[SERIES_KEYS], index=False)
            chunk = chunk.loc[hashes.mod(10_000) < round(series_percent * 100)]
        if chunk.empty:
            continue
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        # The final series may continue in the next chunk.
        last_key = chunk.iloc[-1][SERIES_KEYS]
        final = chunk[SERIES_KEYS].eq(last_key).all(axis=1)
        carry = chunk.loc[final].copy()
        for _, series in chunk.loc[~final].groupby(SERIES_KEYS, sort=False, observed=True):
            yield series[output_columns]
    if carry is not None:
        yield carry[output_columns]


def direct_examples(series, origins, horizon=30):
    """Build direct forecasts with one historical snapshot per origin."""
    dates = pd.to_datetime(series["Date"]).to_numpy(dtype="datetime64[D]")
    demand = series["DailyDemand"].to_numpy(dtype="float64")
    if not len(dates) or np.any(np.diff(dates) != np.timedelta64(1, "D")):
        raise ValueError("Daily series must have consecutive, unique dates.")
    if not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError("Demand must be finite and nonnegative.")
    positions = np.array([(np.datetime64(pd.Timestamp(origin).date(), "D") - dates[0])
                          .astype("int64") for origin in origins])
    positions = positions[(positions >= WEEK - 1) & (positions + horizon < len(demand))]
    if not len(positions):
        return None
    snapshot = np.repeat(positions, horizon)
    leads = np.tile(np.arange(1, horizon + 1), len(positions))
    frame = snapshot_features(series, dates, demand, snapshot, leads)
    frame["Demand"] = demand[snapshot + leads].astype("float32")
    return frame


def snapshot_features(series, dates, demand, snapshot, leads):
    """Use origin-relative history and target-date calendar values."""
    targets = pd.DatetimeIndex(dates[snapshot] + leads.astype("timedelta64[D]"))
    frame = pd.DataFrame({
        "ForecastOrigin": pd.to_datetime(dates[snapshot]),
        "LeadDay": leads.astype("int8"),
        "DayOfWeek": targets.dayofweek.astype("int8"),
        "Month": targets.month.astype("int8"),
        "DayOfMonth": targets.day.astype("int8"),
        "IsWeekend": targets.dayofweek >= 5,
    })
    for key in CATEGORICAL_FEATURES:
        if series[key].nunique(dropna=False) != 1:
            raise ValueError(f"Expected one {key} per series.")
        frame[key] = series[key].iloc[0]
    for lag in (7, 14, 28):
        # Lags are relative to the day after the origin, for every lead.
        indices = snapshot + 1 - lag
        values = np.full(len(snapshot), np.nan, dtype="float32")
        valid = indices >= 0
        values[valid] = demand[indices[valid]]
        frame[f"DemandLag{lag}"] = values
    cumulative = np.concatenate(([0.0], np.cumsum(demand)))
    for window in (7, 28):
        starts = np.maximum(0, snapshot + 1 - window)
        frame[f"RollingMean{window}"] = ((cumulative[snapshot + 1] - cumulative[starts]) /
                                         (snapshot + 1 - starts)).astype("float32")
    return frame


def lightgbm_forecast_features(history, origin, horizon=30):
    """Build prediction inputs without requiring future dates or actual demand."""
    if not isinstance(horizon, int) or not 1 <= horizon <= 30:
        raise ValueError("Horizon must be an integer from 1 to 30.")
    origin = pd.Timestamp(origin).normalize()
    dates = pd.to_datetime(history["Date"]).dt.normalize()
    past = history.loc[dates <= origin].sort_values("Date")
    dates = pd.to_datetime(past["Date"]).to_numpy(dtype="datetime64[D]")
    demand = past["DailyDemand"].to_numpy(dtype="float64")
    if (len(dates) < WEEK or dates[-1] != np.datetime64(origin.date(), "D") or
            np.any(np.diff(dates) != np.timedelta64(1, "D"))):
        raise ValueError("At least seven consecutive days through the origin are required.")
    if not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError("Historical demand must be finite and nonnegative.")
    leads = np.arange(1, horizon + 1)
    frame = snapshot_features(past, dates, demand, np.full(horizon, len(dates) - 1), leads)
    frame["TargetDate"] = pd.to_datetime(dates[-1] + leads.astype("timedelta64[D]"))
    return frame


def lightgbm_snapshot_batch(identities, histories, origin, horizon=30):
    """Build the same origin snapshot for several series at once.

    Histories have 28 columns, with NaN padding before a series became active.
    """
    histories = np.asarray(histories, dtype="float64")
    if (histories.shape != (len(identities), 28) or not 1 <= horizon <= 30 or
            not np.isfinite(histories[:, -WEEK:]).all() or (histories < 0).any()):
        raise ValueError("Invalid historical snapshots.")
    origin = pd.Timestamp(origin).normalize()
    leads = np.tile(np.arange(1, horizon + 1), len(identities))
    targets = pd.DatetimeIndex(origin + pd.to_timedelta(leads, unit="D"))
    frame = pd.DataFrame({
        "ForecastOrigin": origin, "TargetDate": targets, "LeadDay": leads.astype("int8"),
        "DayOfWeek": targets.dayofweek.astype("int8"), "Month": targets.month.astype("int8"),
        "DayOfMonth": targets.day.astype("int8"), "IsWeekend": targets.dayofweek >= 5,
    })
    for key in CATEGORICAL_FEATURES:
        frame[key] = np.repeat([identity[key] for identity in identities], horizon)
    for lag in (7, 14, 28):
        frame[f"DemandLag{lag}"] = np.repeat(histories[:, 28 - lag], horizon).astype("float32")
    for window in (7, 28):
        means = np.nanmean(histories[:, -window:], axis=1)
        frame[f"RollingMean{window}"] = np.repeat(means, horizon).astype("float32")
    return frame


def training_origin_dates(cutoff, training_origins, first_training_origin=None):
    cutoff = pd.Timestamp(cutoff).normalize()
    if training_origins < 1:
        raise ValueError("At least one training origin is required.")
    latest = cutoff - pd.Timedelta(days=60)
    first = (latest - pd.Timedelta(days=28 * (training_origins - 1))
             if first_training_origin is None else pd.Timestamp(first_training_origin).normalize())
    origins = list(pd.date_range(first, latest, freq="28D"))
    if not origins:
        raise ValueError("No training origins precede the inner validation window.")
    return origins


def load_training_sample(cutoff, series_percent, training_origins, first_training_origin=None):
    """Build a bounded sample with a separate final 30-day validation window."""
    cutoff = pd.Timestamp(cutoff).normalize()
    validation_origin = cutoff - pd.Timedelta(days=30)
    origins = training_origin_dates(cutoff, training_origins, first_training_origin) + [validation_origin]
    first_day = origins[0] - pd.Timedelta(days=27)
    frames = []
    row_count = 0
    for series in iter_daily_series(FEATURE_DIR / "forecasting_features.csv", first_day, cutoff,
                                    series_percent=series_percent, include_keys=True):
        frame = direct_examples(series, origins)
        if frame is not None:
            row_count += len(frame)
            if row_count > MAX_EXAMPLE_ROWS:
                raise ValueError("Training sample exceeds the memory budget. Reduce series percent or origins.")
            frames.append(frame)
    if not frames:
        raise ValueError("No eligible training series in the sample.")
    examples = pd.concat(frames, ignore_index=True)
    for key in CATEGORICAL_FEATURES:
        examples[key] = examples[key].astype("category")
    train = examples.loc[examples["ForecastOrigin"] < validation_origin].copy()
    valid = examples.loc[examples["ForecastOrigin"] == validation_origin].copy()
    if train.empty or valid.empty:
        raise ValueError("Training and chronological validation samples must both be nonempty.")
    return train, valid, validation_origin


def prepare_lightgbm_features(frame, categories):
    """Apply the saved category vocabulary in a consistent feature order."""
    features = frame[LIGHTGBM_FEATURES].copy()
    for key in CATEGORICAL_FEATURES:
        # Unseen identifiers become missing categories, handled by LightGBM.
        values = features[key].astype(object)
        values = values.where(values.isin(categories[key]), None)
        features[key] = pd.Categorical(values, categories=categories[key])
    return features


def correct_quantiles(raw):
    """Keep P50 fixed after clipping and move crossed bounds outward."""
    raw = np.asarray(raw, dtype="float64")
    if raw.ndim != 2 or raw.shape[1] != 3 or not np.isfinite(raw).all():
        raise ValueError("Expected finite predictions with shape (rows, 3).")
    crossed = (raw[:, 0] > raw[:, 1]) | (raw[:, 1] > raw[:, 2])
    severity = np.maximum.reduce([raw[:, 0] - raw[:, 1], raw[:, 1] - raw[:, 2],
                                  np.zeros(len(raw))])
    diagnostics = {"CrossedRows": int(crossed.sum()), "Rows": len(raw),
                   "NegativeValues": int((raw < 0).sum()),
                   "MaxCrossing": float(severity.max()) if len(raw) else 0.0}
    clipped = np.maximum(raw, 0)
    clipped[:, 0] = np.minimum(clipped[:, 0], clipped[:, 1])
    clipped[:, 2] = np.maximum(clipped[:, 2], clipped[:, 1])
    return clipped, diagnostics


def pinball_loss(actual, predicted, alpha):
    error = np.asarray(actual) - np.asarray(predicted)
    return float(np.mean(np.maximum(alpha * error, (alpha - 1) * error)))


def train_lightgbm(cutoff, series_percent=2, training_origins=18, smoke_test=False,
                   model_dir=MODEL_DIR, first_training_origin=None):
    """Select tree counts on a chronological holdout, then refit through cutoff."""
    import lightgbm as lgb

    train, valid, validation_origin = load_training_sample(
        cutoff, series_percent, training_origins, first_training_origin)
    categories = {key: sorted(set(train[key].dropna().astype(str))) for key in CATEGORICAL_FEATURES}
    train_x = prepare_lightgbm_features(train, categories)
    valid_x = prepare_lightgbm_features(valid, categories)
    rounds = []
    raw_predictions = []
    losses = {}
    for alpha in (0.10, 0.50, 0.90):
        model = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **LIGHTGBM_CONFIG)
        if "eval_X" in inspect.signature(model.fit).parameters:
            validation = {"eval_X": valid_x, "eval_y": valid["Demand"]}
        else:
            validation = {"eval_set": [(valid_x, valid["Demand"])]}
        model.fit(train_x, train["Demand"], **validation, eval_metric="quantile",
                  callbacks=[lgb.early_stopping(20, verbose=False)])
        best = int(model.best_iteration_ or LIGHTGBM_CONFIG["n_estimators"])
        rounds.append(best)
        prediction = model.predict(valid_x, num_iteration=best)
        raw_predictions.append(prediction)
        losses[str(alpha)] = {"BestIteration": best,
                              "ValidationPinball": pinball_loss(valid["Demand"], prediction, alpha)}
        del model
    corrected, crossings = correct_quantiles(np.column_stack(raw_predictions))
    if corrected.shape != (len(valid), 3):
        raise ValueError("Unexpected validation prediction shape.")
    report = {"TrainingRows": len(train), "ValidationRows": len(valid),
              "ValidationOrigin": str(validation_origin.date()), "Quantiles": losses,
              "RawPredictionDiagnostics": crossings,
              "CorrectedPinball": {str(alpha): pinball_loss(valid["Demand"], corrected[:, i], alpha)
                                   for i, alpha in enumerate((0.10, 0.50, 0.90))}}
    del train_x, valid_x, raw_predictions, corrected
    if smoke_test:
        return report

    # The holdout has served model selection. Refit with its observations included.
    all_rows = pd.concat([train, valid], ignore_index=True)
    del train, valid
    categories = {key: sorted(set(all_rows[key].dropna().astype(str))) for key in CATEGORICAL_FEATURES}
    all_x = prepare_lightgbm_features(all_rows, categories)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lightgbm-", dir=model_dir) as temporary:
        staging = Path(temporary)
        files = []
        for alpha, label, trees in zip((0.10, 0.50, 0.90), ("p10", "p50", "p90"), rounds):
            config = {**LIGHTGBM_CONFIG, "n_estimators": trees}
            model = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **config)
            model.fit(all_x, all_rows["Demand"])
            name = f"lightgbm_{label}.txt"
            model.booster_.save_model(str(staging / name))
            files.append(name)
            del model
        metadata = {"TrainingCutoff": str(pd.Timestamp(cutoff).date()),
                    "FeatureNames": LIGHTGBM_FEATURES, "CategoricalFeatures": CATEGORICAL_FEATURES,
                    "Categories": categories, "Config": LIGHTGBM_CONFIG, "BestIterations": rounds,
                    "LightGBMVersion": lgb.__version__, "PandasVersion": pd.__version__,
                    "SeriesPercent": series_percent, "Sampling": "pandas_series_key_hash_mod_10000",
                    "TrainingOriginDates": [str(date.date()) for date in
                                            training_origin_dates(cutoff, training_origins, first_training_origin)],
                    "DemandDefinition": "gross positive sales units by date, store, product and record origin",
                    "TrainingOrigins": len(training_origin_dates(cutoff, training_origins, first_training_origin)),
                    "ValidationReport": report,
                    "Models": files, "PredictionCorrection": "clip at zero, expand bounds around P50"}
        (staging / "lightgbm_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for name in files + ["lightgbm_metadata.json"]:
            (staging / name).replace(model_dir / name)
    return report


def load_lightgbm(model_dir=MODEL_DIR):
    """Load boosters once for repeated batch predictions."""
    import lightgbm as lgb

    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / "lightgbm_metadata.json").read_text(encoding="utf-8"))
    if metadata["FeatureNames"] != LIGHTGBM_FEATURES:
        raise ValueError("Saved feature names differ from the current implementation.")
    return metadata, [lgb.Booster(model_file=str(model_dir / name)) for name in metadata["Models"]]


def predict_lightgbm(frame, model_dir=MODEL_DIR, bundle=None):
    """Return ordered predictions and raw crossing diagnostics."""
    metadata, boosters = load_lightgbm(model_dir) if bundle is None else bundle
    features = prepare_lightgbm_features(frame, metadata["Categories"])
    predictions = [booster.predict(features, num_threads=2) for booster in boosters]
    values, diagnostics = correct_quantiles(np.column_stack(predictions))
    return pd.DataFrame(values, columns=["P10", "P50", "P90"], index=frame.index), diagnostics


def main():
    parser = argparse.ArgumentParser(description="Calibrate or train retail forecasting models.")
    parser.add_argument("--model", choices=["seasonal", "lightgbm"], default="seasonal")
    parser.add_argument("--cutoff", help="Last available date, YYYY-MM-DD")
    parser.add_argument("--series-percent", type=float, default=2,
                        help="Deterministic percentage of series for LightGBM training")
    parser.add_argument("--training-origins", type=int, default=18)
    parser.add_argument("--smoke-test", action="store_true", help="Validate without saving models")
    args = parser.parse_args()
    if args.cutoff:
        cutoff = pd.Timestamp(args.cutoff).normalize()
    else:
        summary = json.loads((FEATURE_DIR / "feature_validation.json").read_text(encoding="utf-8"))
        cutoff = pd.Timestamp(summary["last_date"])
    if args.model == "lightgbm":
        report = train_lightgbm(cutoff, args.series_percent, args.training_origins, args.smoke_test)
        try:
            import psutil
            memory = psutil.Process().memory_info()
            report["PeakWorkingSetMB"] = round(getattr(memory, "peak_wset", memory.rss) / 1024**2, 1)
        except ImportError:
            pass
        print(json.dumps(report, indent=2))
        return
    if args.smoke_test:
        parser.error("--smoke-test requires --model lightgbm")
    origins = [cutoff - pd.Timedelta(days=days) for days in (90, 60, 30)]
    series = iter_daily_series(FEATURE_DIR / "forecasting_features.csv",
                               origins[0] - pd.Timedelta(days=6), cutoff)
    calibration = calibrate_seasonal_naive(series, origins, cutoff)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output = MODEL_DIR / "seasonal_naive.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(f"Saved {output.name} using {calibration['Windows']:,} historical windows.")


if __name__ == "__main__":
    main()
