"""Tests for chronological folds and backtesting metrics."""

import unittest

import numpy as np
import pandas as pd

from backtesting import finish_metrics, make_folds, metric_statistics
from train_models import training_origin_dates
from train_models import training_origin_dates


class BacktestingTests(unittest.TestCase):
    def test_expanding_folds(self):
        folds = make_folds("2011-12-09")
        self.assertEqual(len(folds), 3)
        for fold in folds:
            self.assertEqual(fold["ValidationStart"], fold["Origin"] + pd.Timedelta(days=1))
            self.assertEqual((fold["ValidationEnd"] - fold["Origin"]).days, 30)
        for previous, current in zip(folds, folds[1:]):
            self.assertEqual(previous["ValidationEnd"], current["Origin"])
        first = training_origin_dates(folds[-1]["Origin"], 18)[0]
        schedules = [set(training_origin_dates(fold["Origin"], 18, first)) for fold in folds]
        self.assertTrue(schedules[0] < schedules[1] < schedules[2])
        first = training_origin_dates(folds[-1]["Origin"], 18)[0]
        schedules = [set(training_origin_dates(fold["Origin"], 18, first)) for fold in folds]
        self.assertTrue(schedules[0] < schedules[1] < schedules[2])

    def test_metrics_and_zero_wape(self):
        frame = pd.DataFrame({"RecordOrigin": ["original"] * 3, "StoreID": ["A", "A", "B"],
                              "ProductCategory": ["X", "X", "Y"], "LeadDay": [1, 2, 3],
                              "Demand": [2, 4, 0]})
        predictions = np.array([[1, 2, 3], [1, 2, 4], [0, 0, 0]], dtype=float)
        stats = finish_metrics(metric_statistics(frame, predictions, 14))
        overall = stats.loc[stats["GroupLevel"] == "overall"].iloc[0]
        self.assertAlmostEqual(overall["MAE"], 2 / 3)
        self.assertAlmostEqual(overall["RMSE"], np.sqrt(4 / 3))
        self.assertAlmostEqual(overall["WAPEPercent"], 100 / 3)
        self.assertEqual(overall["CoveragePercent"], 100)
        self.assertAlmostEqual(overall["MeanIntervalWidth"], 5 / 3)
        zero = stats.loc[(stats["GroupLevel"] == "store") & (stats["StoreID"] == "B")].iloc[0]
        self.assertTrue(np.isnan(zero["WAPEPercent"]))

    def test_rejects_invalid_predictions(self):
        frame = pd.DataFrame({"RecordOrigin": ["original"], "StoreID": ["A"],
                              "ProductCategory": ["X"], "LeadDay": [1], "Demand": [1]})
        with self.assertRaises(ValueError):
            metric_statistics(frame, np.array([[0, np.inf, 1]]), 14)


if __name__ == "__main__":
    unittest.main()
