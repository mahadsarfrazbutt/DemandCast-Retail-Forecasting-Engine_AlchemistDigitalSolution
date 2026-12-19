"""Small end-to-end check for the opt-in fold data wiring."""

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtesting import make_folds
from causal_backtesting import run_causal_backtest


@unittest.skipUnless(importlib.util.find_spec("lightgbm"), "LightGBM is not installed")
class CausalBacktestTests(unittest.TestCase):
    def test_small_three_fold_run(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir, fold_root = root / "features", root / "folds"
            feature_dir.mkdir()
            dates = pd.date_range("2019-01-01", "2020-12-31")
            original = []
            for product in ("001", "002"):
                original.append(pd.DataFrame({
                    "Date": dates, "DailyDemand": np.arange(len(dates)) % 5,
                    "StoreID": "ST001", "StockCode": product, "ProductCategory": "Decor",
                    "RecordOrigin": "original", "IsSyntheticTransaction": False,
                }))
            pd.concat(original).to_csv(feature_dir / "forecasting_features.csv", index=False)
            folds = make_folds(dates[-1])
            for fold in folds:
                path = fold_root / str(fold["Origin"].date())
                path.mkdir(parents=True)
                (path / "manifest.json").write_text(json.dumps({
                    "TrainingCutoff": str(fold["Origin"].date()),
                    "ValidationEnd": str(fold["ValidationEnd"].date()),
                }))
                pd.DataFrame({"StockCode": ["001", "002"], "ProductCategory": ["Decor", "Decor"]}).to_csv(
                    path / "product_category_map.csv", index=False)
                pd.DataFrame({"InvoiceDate": dates[::5], "StoreID": "ST002", "StockCode": "001",
                              "ProductCategory": "Decor", "Quantity": 2}).to_csv(
                    path / "synthetic_store_demand.csv", index=False)
            config = {"origin_spacing": 84, "origin_count": 2, "series_percent": 100, "max_rounds": 3}
            with patch("causal_backtesting.FEATURE_DIR", feature_dir):
                result = run_causal_backtest(dates[-1], root / "results", fold_root, config)
            metrics = pd.read_csv(result / "metrics_by_group.csv")
            self.assertEqual(set(metrics["Fold"]), {1, 2, 3})
            self.assertEqual(set(metrics["Model"]), {"LightGBM", "SeasonalNaive"})
            self.assertEqual(set(metrics["Horizon"]), {14, 30})
            segments = pd.read_csv(result / "demand_segments.csv", keep_default_na=False)
            self.assertEqual(set(segments["SegmentType"]), {"DemandFrequency", "ActualBucket"})
            self.assertTrue(segments.loc[segments["Segment"].eq("zero"), "WAPEPercent"].eq("undefined").all())


if __name__ == "__main__":
    unittest.main()
