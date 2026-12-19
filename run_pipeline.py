"""Run the development and full forecasting pipelines with resource monitoring."""

import argparse
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import psutil

from backtesting import run_backtest
from features import FEATURE_DIR, PROJECT_DIR, SERIES_KEYS
from forecasting import export_forecasts
from pipeline_checks import check_features, check_transactions, file_hash, source_hashes
from train_models import calibrate_seasonal_naive, iter_daily_series


TEST_DIR = PROJECT_DIR / "outputs" / "testing"
FULL_CONFIG = {"origin_spacing": 84, "origin_count": 5, "series_percent": 100, "max_rounds": 200}
DEV_CONFIG = {"origin_spacing": 84, "origin_count": 2, "series_percent": 100, "max_rounds": 12}


class Monitor:
    """Sample process memory and CPU while recording elapsed stage times."""

    def __init__(self):
        self.process = psutil.Process()
        self.stages = {}

    @contextmanager
    def stage(self, name):
        stop = threading.Event()
        peak = [self.process.memory_info().rss]
        available = [psutil.virtual_memory().available]

        def sample():
            while not stop.wait(0.5):
                peak[0] = max(peak[0], self.process.memory_info().rss)
                available[0] = min(available[0], psutil.virtual_memory().available)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        wall, cpu = time.perf_counter(), time.process_time()
        print(f"Starting {name}...", flush=True)
        try:
            yield
        finally:
            stop.set()
            thread.join()
            peak[0] = max(peak[0], self.process.memory_info().rss)
            elapsed = time.perf_counter() - wall
            cpu_seconds = time.process_time() - cpu
            self.stages[name] = {"WallSeconds": round(elapsed, 2), "CPUSeconds": round(cpu_seconds, 2),
                                 "AverageCPUPercent": round(100 * cpu_seconds / elapsed, 1),
                                 "PeakRSSMB": round(peak[0] / 1024**2, 1),
                                 "MinAvailableMB": round(available[0] / 1024**2, 1)}
            print(f"Finished {name} in {elapsed:.1f}s, peak RSS {peak[0] / 1024**2:.0f} MB.", flush=True)


def create_dev_subset(directory, percent=0.5):
    """Select whole series deterministically, preserving chronological rows."""
    directory.mkdir(parents=True, exist_ok=True)
    columns = ["Date", "DailyDemand"] + SERIES_KEYS
    types = {key: "string" for key in SERIES_KEYS if key != "IsSyntheticTransaction"}
    written = 0
    with (directory / "forecasting_features.csv").open("w", encoding="utf-8", newline="") as file:
        for chunk in pd.read_csv(FEATURE_DIR / "forecasting_features.csv", usecols=columns,
                                 dtype=types, chunksize=200_000):
            hashes = pd.util.hash_pandas_object(chunk[SERIES_KEYS], index=False)
            selected = chunk.loc[hashes.mod(10_000) < round(percent * 100)]
            if not selected.empty:
                selected.to_csv(file, index=False, header=written == 0)
                written += len(selected)
    if not written:
        raise ValueError("Development subset is empty.")
    summary = json.loads((FEATURE_DIR / "feature_validation.json").read_text(encoding="utf-8"))
    (directory / "feature_validation.json").write_text(json.dumps(summary), encoding="utf-8")
    return written


def run_pipeline(feature_dir, work, config, folds, monitor, evaluation_percent=100):
    feature_dir, work = Path(feature_dir), Path(work)
    cutoff = pd.Timestamp(json.loads((feature_dir / "feature_validation.json").read_text(encoding="utf-8"))["last_date"])
    feature_path = feature_dir / "forecasting_features.csv"
    models = work / "models"
    models.mkdir(parents=True, exist_ok=True)
    with monitor.stage("backtesting"):
        run_backtest(cutoff, work / "backtesting", n_folds=folds, feature_path=feature_path,
                     evaluation_percent=evaluation_percent, disk_config=config, monitor=monitor)
    with monitor.stage("final_training"):
        from disk_training import train_disk_models
        first = cutoff - pd.Timedelta(days=60 + config["origin_spacing"] * (config["origin_count"] - 1))
        train_disk_models(feature_path, cutoff, models, first_origin=first, **config)
        origins = [cutoff - pd.Timedelta(days=d) for d in (90, 60, 30)]
        calibration = calibrate_seasonal_naive(
            iter_daily_series(feature_path, origins[0] - pd.Timedelta(days=6), cutoff), origins, cutoff)
        (models / "seasonal_naive.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    with monitor.stage("forecasting"):
        export_forecasts(output_dir=work / "forecasts", model_dir=models, feature_dir=feature_dir)
    return monitor.stages


def tree_hashes(directory):
    return {str(path.relative_to(directory)): file_hash(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def tree_size(directory):
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def publish(work):
    destinations = {"backtesting": PROJECT_DIR / "outputs/backtesting",
                    "forecasts": PROJECT_DIR / "outputs/forecasts", "models": PROJECT_DIR / "models"}
    for name, destination in destinations.items():
        destination.mkdir(parents=True, exist_ok=True)
        for path in (work / name).iterdir():
            if path.is_file():
                path.replace(destination / path.name)


def main():
    parser = argparse.ArgumentParser(description="Run bounded development tests before full forecasting.")
    parser.add_argument("--mode", choices=["all", "dev", "full"], default="all")
    parser.add_argument("--verify-previous", action="store_true", help="Compare full outputs with the prior full run")
    args = parser.parse_args()
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    monitor = Monitor()
    initial = source_hashes()
    report = {"Configuration": {"Development": DEV_CONFIG, "Full": FULL_CONFIG}, "Stages": monitor.stages}
    with TemporaryDirectory(prefix=".pipeline-", dir=PROJECT_DIR) as temporary:
        work = Path(temporary)
        if args.mode in ("all", "dev"):
            with monitor.stage("development_subset"):
                rows = create_dev_subset(work / "dev_data")
            report["DevelopmentFeatureRows"] = rows
            for run in (1, 2):
                with monitor.stage(f"development_run_{run}"):
                    run_pipeline(work / "dev_data", work / f"dev_{run}", DEV_CONFIG, 1, Monitor())
            first, second = tree_hashes(work / "dev_1"), tree_hashes(work / "dev_2")
            if first != second:
                different = [key for key in first.keys() | second.keys() if first.get(key) != second.get(key)]
                raise ValueError(f"Development outputs differ: {different}")
            report["DevelopmentReproducible"] = True
            report["DevelopmentHashes"] = first
            (TEST_DIR / "development.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.mode in ("all", "full"):
            if not (TEST_DIR / "development.json").exists():
                raise ValueError("Run the development test successfully before the full configuration.")
            with monitor.stage("source_integrity"):
                report.update(check_transactions())
            with monitor.stage("feature_integrity"):
                report["FeatureValidation"] = check_features()
            with monitor.stage("full_pipeline"):
                report["FullStages"] = run_pipeline(FEATURE_DIR, work / "full", FULL_CONFIG, 3, Monitor())
            report["FullOutputBytes"] = tree_size(work / "full")
            report["ModelBytes"] = tree_size(work / "full/models")
            report["ModelFileBytes"] = {path.name: path.stat().st_size
                                        for path in (work / "full/models").iterdir() if path.is_file()}
            report["FullHashes"] = tree_hashes(work / "full")
            if args.verify_previous:
                previous = json.loads((TEST_DIR / "performance_full.json").read_text(encoding="utf-8"))
                if report["FullHashes"] != previous["FullHashes"]:
                    different = [key for key in report["FullHashes"].keys() | previous["FullHashes"].keys()
                                 if report["FullHashes"].get(key) != previous["FullHashes"].get(key)]
                    raise ValueError(f"Full outputs differ from the previous run: {different}")
                report["FullReproducible"] = True
            publish(work / "full")
        with monitor.stage("source_hash_recheck"):
            if source_hashes() != initial:
                raise ValueError("An input file changed during the pipeline.")
        report["SourcesUnchanged"] = True
        report["SourceHashes"] = initial
        report["FeatureBytes"] = (FEATURE_DIR / "forecasting_features.csv").stat().st_size
    suffix = f"{args.mode}_repeat" if args.verify_previous else args.mode
    (TEST_DIR / f"performance_{suffix}.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
