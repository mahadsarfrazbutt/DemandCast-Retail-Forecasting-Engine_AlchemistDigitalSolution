"""Disk-backed global LightGBM training for the full set of eligible series."""

import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import psutil

from train_models import (
    CATEGORICAL_FEATURES, LIGHTGBM_FEATURES, WEEK, iter_daily_series,
    lightgbm_snapshot_batch,
)


def memory_guard(environment):
    """Stop boosting if the machine is under severe memory pressure."""
    if environment.iteration % 5:
        return
    if psutil.virtual_memory().available < 128 * 1024**2:
        raise MemoryError("Less than 128 MB of system memory is available.")
    if psutil.Process().memory_info().rss > 3 * 1024**3:
        raise MemoryError("Training exceeded the 3 GB process memory budget.")


memory_guard.order = 5


def write_examples(feature_path, cutoff, first_origin, origin_spacing, series_percent, directory):
    """Write origin-anchored examples to compact float32 files."""
    cutoff = pd.Timestamp(cutoff).normalize()
    first_origin = pd.Timestamp(first_origin).normalize()
    origins = list(pd.date_range(first_origin, cutoff - pd.Timedelta(days=60), freq=f"{origin_spacing}D"))
    if not origins:
        raise ValueError("No training origins before the inner holdout.")
    validation_origin = cutoff - pd.Timedelta(days=30)
    all_origins = origins + [validation_origin]
    vocab = {key: {} for key in CATEGORICAL_FEATURES}
    paths = {"train": directory / "train.bin", "valid": directory / "valid.bin"}
    rows = {"train": 0, "valid": 0}
    pending = {origin: [] for origin in all_origins}
    batch_count = 0

    def flush(handles):
        for origin, entries in pending.items():
            if not entries:
                continue
            identities = [entry[0] for entry in entries]
            histories = np.asarray([entry[1] for entry in entries])
            targets = np.concatenate([entry[2] for entry in entries])
            frame = lightgbm_snapshot_batch(identities, histories, origin)
            columns = []
            for key in LIGHTGBM_FEATURES:
                if key in vocab:
                    codes = []
                    for identity in identities:
                        value = identity[key]
                        codes.append(vocab[key].setdefault(value, len(vocab[key])))
                    columns.append(np.repeat(codes, 30))
                else:
                    columns.append(frame[key].to_numpy())
            records = np.column_stack(columns + [targets]).astype("float32")
            split = "valid" if origin == validation_origin else "train"
            records.tofile(handles[split])
            rows[split] += len(records)
            entries.clear()

    with paths["train"].open("wb") as train_file, paths["valid"].open("wb") as valid_file:
        handles = {"train": train_file, "valid": valid_file}
        for series in iter_daily_series(feature_path, first_origin - pd.Timedelta(days=27), cutoff,
                                        series_percent=series_percent, include_keys=True):
            dates = series["Date"].to_numpy(dtype="datetime64[D]")
            values = series["DailyDemand"].to_numpy(dtype="float32")
            if np.any(np.diff(dates) != np.timedelta64(1, "D")) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Training series must be consecutive and nonnegative.")
            identity = {key: series[key].iloc[0] for key in CATEGORICAL_FEATURES}
            for origin in all_origins:
                pos = int((np.datetime64(origin.date(), "D") - dates[0]) / np.timedelta64(1, "D"))
                if pos < WEEK - 1 or pos + 30 >= len(values):
                    continue
                history = values[max(0, pos - 27):pos + 1]
                snapshot = np.full(28, np.nan, dtype="float32")
                snapshot[-len(history):] = history
                pending[origin].append((identity, snapshot, values[pos + 1:pos + 31].copy()))
            batch_count += 1
            if batch_count >= 500:
                flush(handles)
                batch_count = 0
        flush(handles)
    if not rows["train"] or not rows["valid"]:
        raise ValueError("Both training and inner validation examples are required.")
    categories = {key: list(mapping) for key, mapping in vocab.items()}
    return paths, rows, categories, origins, validation_origin


def train_disk_models(feature_path, cutoff, model_dir, first_origin, origin_spacing=84,
                      origin_count=5, series_percent=100, max_rounds=200):
    """Select rounds inside the training period and refit all eligible examples."""
    import lightgbm as lgb

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".disk-training-", dir=model_dir) as temporary:
        work = Path(temporary)
        paths, rows, categories, origins, validation_origin = write_examples(
            feature_path, cutoff, first_origin, origin_spacing, series_percent, work)
        width = len(LIGHTGBM_FEATURES) + 1

        class DiskSequence(lgb.Sequence):
            batch_size = 8192

            def __init__(self, path, count):
                self.path = path
                self.count = count

            def __len__(self):
                return self.count

            def __getitem__(self, index):
                if isinstance(index, slice):
                    start, stop, step = index.indices(self.count)
                    if step != 1:
                        raise ValueError("Only contiguous slices are supported.")
                    count = stop - start
                else:
                    start, count = int(index), 1
                with self.path.open("rb") as file:
                    file.seek(start * width * 4)
                    data = np.fromfile(file, dtype="float32", count=count * width).reshape(count, width)
                features = np.ascontiguousarray(data[:, :-1])
                # LightGBM requires double precision for individual bin-sampling rows.
                return features if isinstance(index, slice) else features[0].astype("float64")

        def read_labels(path, count):
            data = np.memmap(path, dtype="float32", mode="r", shape=(count, width))
            labels = np.array(data[:, -1])
            data._mmap.close()
            return labels

        train = DiskSequence(paths["train"], rows["train"])
        valid = DiskSequence(paths["valid"], rows["valid"])
        train_labels = read_labels(paths["train"], rows["train"])
        valid_labels = read_labels(paths["valid"], rows["valid"])
        categorical = [LIGHTGBM_FEATURES.index(key) for key in CATEGORICAL_FEATURES]
        config = {
            "objective": "quantile", "metric": "quantile", "learning_rate": 0.05,
            "num_leaves": 15, "max_depth": 6, "min_data_in_leaf": 30,
            "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8,
            "num_threads": 2, "seed": 42, "deterministic": True, "force_col_wise": True,
            "max_bin": 63, "bin_construct_sample_cnt": 20000, "histogram_pool_size": 32,
            "verbosity": -1,
        }
        dataset_params = {key: config[key] for key in
                          ("max_bin", "bin_construct_sample_cnt", "feature_pre_filter") if key in config}
        dataset_params.update(feature_pre_filter=False, num_threads=2)
        train_set = lgb.Dataset(train, label=train_labels, feature_name=LIGHTGBM_FEATURES,
                                categorical_feature=categorical, params=dataset_params)
        valid_set = lgb.Dataset(valid, label=valid_labels, reference=train_set,
                                categorical_feature=categorical, params=dataset_params)
        best_rounds = []
        for alpha in (0.1, 0.5, 0.9):
            model = lgb.train({**config, "alpha": alpha}, train_set, num_boost_round=max_rounds,
                              valid_sets=[valid_set],
                              callbacks=[memory_guard, lgb.early_stopping(20, verbose=False)])
            best_rounds.append(int(model.best_iteration or max_rounds))
            del model
        del train_set, valid_set
        gc.collect()

        # LightGBM reads the two disk sequences without concatenating feature arrays.
        labels = np.concatenate([train_labels, valid_labels])
        full_set = lgb.Dataset([train, valid], label=labels, feature_name=LIGHTGBM_FEATURES,
                               categorical_feature=categorical, params=dataset_params)
        names = []
        for alpha, label, rounds in zip((0.1, 0.5, 0.9), ("p10", "p50", "p90"), best_rounds):
            model = lgb.train({**config, "alpha": alpha}, full_set, num_boost_round=rounds,
                              callbacks=[memory_guard])
            name = f"lightgbm_{label}.txt"
            model.save_model(str(work / name))
            names.append(name)
            del model
        del full_set
        gc.collect()
        report = {"TrainingRows": rows["train"], "ValidationRows": rows["valid"],
                  "TrainingOrigins": len(origins), "FirstTrainingOrigin": str(origins[0].date()),
                  "LastTrainingOrigin": str(origins[-1].date()),
                  "ValidationOrigin": str(validation_origin.date()), "BestIterations": best_rounds}
        metadata = {"TrainingCutoff": str(pd.Timestamp(cutoff).date()), "FeatureNames": LIGHTGBM_FEATURES,
                    "CategoricalFeatures": CATEGORICAL_FEATURES, "Categories": categories,
                    "Config": config, "BestIterations": best_rounds, "Models": names,
                    "LightGBMVersion": lgb.__version__, "PandasVersion": pd.__version__,
                    "SeriesPercent": series_percent, "TrainingOrigins": len(origins),
                    "TrainingOriginDates": [str(date.date()) for date in origins],
                    "ValidationReport": report, "DemandDefinition": "gross positive sales units",
                    "PredictionCorrection": "clip at zero, expand bounds around P50"}
        (work / "lightgbm_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        # Release mappings before removing temporary files on Windows.
        del labels
        del train, valid, train_labels, valid_labels
        gc.collect()
        for name in names + ["lightgbm_metadata.json"]:
            (work / name).replace(model_dir / name)
    return report
