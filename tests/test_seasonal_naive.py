"""Checks for weekly alignment and past-only interval calibration."""

import unittest

import numpy as np
import pandas as pd

from train_models import calibrate_seasonal_naive, predict_seasonal_naive, seasonal_values


class SeasonalNaiveTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame({
            "Date": pd.date_range("2020-01-01", periods=100),
            "DailyDemand": np.tile(np.arange(1, 8), 15)[:100],
        })
        self.origin = pd.Timestamp("2020-03-15")
        self.calibration = calibrate_seasonal_naive(
            [self.history], ["2020-01-14", "2020-02-13"], self.origin)

    def test_both_horizons_repeat_observed_week(self):
        week = self.history.loc[self.history["Date"].between(
            self.origin - pd.Timedelta(days=6), self.origin), "DailyDemand"].to_numpy()
        for horizon in (14, 30):
            result = predict_seasonal_naive(self.history, self.origin, horizon, self.calibration)
            self.assertEqual(len(result), horizon)
            self.assertEqual(result["TargetDate"].iloc[0], self.origin + pd.Timedelta(days=1))
            self.assertEqual(result["TargetDate"].iloc[-1], self.origin + pd.Timedelta(days=horizon))
            np.testing.assert_array_equal(result["P50"], np.resize(week, horizon))
            self.assertTrue((result["P10"] >= 0).all())
            self.assertTrue((result["P10"] <= result["P50"]).all())
            self.assertTrue((result["P50"] <= result["P90"]).all())

    def test_future_actuals_do_not_change_forecast_or_calibration(self):
        changed = self.history.copy()
        changed.loc[changed["Date"] > self.origin, "DailyDemand"] = 999999
        before = predict_seasonal_naive(self.history, self.origin, 30, self.calibration)
        after = predict_seasonal_naive(changed, self.origin, 30, self.calibration)
        pd.testing.assert_frame_equal(before, after)
        recalibrated = calibrate_seasonal_naive(
            [changed], ["2020-01-14", "2020-02-13"], self.origin)
        self.assertEqual(self.calibration, recalibrated)

    def test_rejects_future_calibration_and_incomplete_week(self):
        with self.assertRaises(ValueError):
            predict_seasonal_naive(self.history, "2020-03-14", 14, self.calibration)
        with self.assertRaises(ValueError):
            seasonal_values(self.history.drop(index=74), self.origin, 14)
        with self.assertRaises(ValueError):
            calibrate_seasonal_naive([self.history], ["2020-03-01"], self.origin)

    def test_negative_offsets_are_clipped_and_ordered(self):
        calibration = {"Cutoff": str(self.origin.date()), "Groups": {"unspecified": {"Offsets": [
            {"P10Error": -100, "P90Error": -10} for _ in range(30)]}}}
        result = predict_seasonal_naive(self.history, self.origin, 30, calibration)
        self.assertTrue((result["P10"] == 0).all())
        self.assertTrue((result["P90"] == result["P50"]).all())

    def test_record_origins_are_calibrated_separately(self):
        original = self.history.assign(RecordOrigin="original")
        synthetic = self.history.assign(RecordOrigin="synthetic", DailyDemand=10)
        calibration = calibrate_seasonal_naive(
            [original, synthetic], ["2020-01-14", "2020-02-13"], self.origin)
        self.assertEqual(set(calibration["Groups"]), {"original", "synthetic"})
        result = predict_seasonal_naive(synthetic, self.origin, 14, calibration)
        self.assertTrue((result["P50"] == 10).all())


if __name__ == "__main__":
    unittest.main()
