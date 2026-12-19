"""Checks for direct forecast snapshots and quantile correction."""

import unittest

import numpy as np
import pandas as pd

from train_models import (
    LIGHTGBM_FEATURES, correct_quantiles, direct_examples, lightgbm_forecast_features,
    lightgbm_snapshot_batch,
)


class LightGBMFeatureTests(unittest.TestCase):
    def test_features_do_not_use_future_demand(self):
        series = pd.DataFrame({
            "Date": pd.date_range("2020-01-01", periods=80),
            "DailyDemand": np.arange(80, dtype=float),
            "StoreID": "ST001", "StockCode": "00123",
            "ProductCategory": "Decor", "RecordOrigin": "original",
        })
        origin = pd.Timestamp("2020-02-10")
        before = direct_examples(series, [origin])
        series.loc[series["Date"] > origin, "DailyDemand"] = 9999
        after = direct_examples(series, [origin])
        pd.testing.assert_frame_equal(before.drop(columns="Demand"), after.drop(columns="Demand"))
        self.assertEqual(before["DemandLag7"].iloc[0], 34)
        self.assertEqual(before["RollingMean7"].iloc[0], 37)
        self.assertEqual(len(before), 30)
        forecast = lightgbm_forecast_features(series, origin)
        pd.testing.assert_frame_equal(before.drop(columns="Demand"), forecast.drop(columns="TargetDate"))

    def test_ordering_and_diagnostics(self):
        values, diagnostics = correct_quantiles([[4, 2, 1], [-3, -2, -1], [0, 1, 3]])
        np.testing.assert_array_equal(values, [[2, 2, 2], [0, 0, 0], [0, 1, 3]])
        self.assertEqual(diagnostics["CrossedRows"], 1)
        self.assertEqual(diagnostics["NegativeValues"], 3)
        with self.assertRaises(ValueError):
            correct_quantiles([[0, np.nan, 1]])

    def test_batch_snapshots_match_single_series(self):
        origin = pd.Timestamp("2020-02-10")
        identities, histories, expected = [], [], []
        for length, stock in ((7, "001"), (18, "002"), (28, "003")):
            identity = {"StoreID": "ST001", "StockCode": stock,
                        "ProductCategory": "Decor", "RecordOrigin": "original"}
            history = pd.DataFrame({"Date": pd.date_range(end=origin, periods=length),
                                    "DailyDemand": np.arange(length, dtype=float), **identity})
            expected.append(lightgbm_forecast_features(history, origin)[LIGHTGBM_FEATURES])
            padded = np.full(28, np.nan)
            padded[-length:] = history["DailyDemand"]
            histories.append(padded)
            identities.append(identity)
        actual = lightgbm_snapshot_batch(identities, histories, origin)[LIGHTGBM_FEATURES]
        pd.testing.assert_frame_equal(actual, pd.concat(expected, ignore_index=True), check_dtype=False)


if __name__ == "__main__":
    unittest.main()
