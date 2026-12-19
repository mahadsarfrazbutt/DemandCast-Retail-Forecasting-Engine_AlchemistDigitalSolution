"""Check that future transactions cannot change fitted fold data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from prepare_fold_data import FoldDailySource, fit_category_map, fit_simulation


class FoldDataTests(unittest.TestCase):
    def test_future_rows_do_not_change_mapping_or_rates(self):
        history = pd.DataFrame([
            ["2011-01-01 10:00:00", "A", "RED MUG", "1", 3, 2.0],
            ["2011-01-02 10:00:00", "B", "BLUE LAMP", "2", 2, 5.0],
        ], columns=["InvoiceDate", "StockCode", "Description", "InvoiceNo", "Quantity", "UnitPrice"])
        future = pd.DataFrame([
            ["2011-02-01 10:00:00", "A", "RED LAMP", "3", 900, 200.0],
            ["2011-02-02 10:00:00", "C", "GIFT BAG", "4", 800, 300.0],
        ], columns=history.columns)
        with TemporaryDirectory() as directory:
            first, second = Path(directory) / "first.csv", Path(directory) / "second.csv"
            history.to_csv(first, index=False)
            pd.concat([history, future]).to_csv(second, index=False)
            map_a = fit_category_map(first, "2011-01-31")
            map_b = fit_category_map(second, "2011-01-31")
            pd.testing.assert_frame_equal(map_a, map_b)
            self.assertEqual(fit_simulation(first, "2011-01-31", map_a),
                             fit_simulation(second, "2011-01-31", map_b))
            self.assertNotIn("C", set(map_b["StockCode"]))

    def test_fold_source_replaces_old_simulation_and_categories(self):
        import json
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fold = root / "fold"
            fold.mkdir()
            (fold / "manifest.json").write_text(json.dumps({"ValidationEnd": "2020-01-10"}))
            pd.DataFrame({"StockCode": ["A"], "ProductCategory": ["Decor"]}).to_csv(
                fold / "product_category_map.csv", index=False)
            dates = pd.date_range("2020-01-01", periods=10)
            original = pd.DataFrame({"Date": dates, "DailyDemand": 1, "StoreID": "ST001",
                                     "StockCode": "A", "ProductCategory": "Old",
                                     "RecordOrigin": "original", "IsSyntheticTransaction": False})
            old = original.assign(RecordOrigin="synthetic", IsSyntheticTransaction=True, DailyDemand=99)
            pd.concat([original, old]).to_csv(root / "features.csv", index=False)
            pd.DataFrame({"InvoiceDate": [dates[2]], "StoreID": ["ST001"], "StockCode": ["A"],
                          "ProductCategory": ["Decor"], "Quantity": [3]}).to_csv(
                fold / "synthetic_store_demand.csv", index=False)
            series = list(FoldDailySource(fold, root / "features.csv").iter_series(
                dates[0], dates[-1], include_keys=True))
            self.assertEqual(len(series), 2)
            self.assertEqual(series[0]["ProductCategory"].iloc[0], "Decor")
            self.assertEqual(series[0]["DailyDemand"].sum(), 10)
            self.assertEqual(series[1]["DailyDemand"].sum(), 3)
            with self.assertRaises(ValueError):
                list(FoldDailySource(fold, root / "features.csv").iter_series(
                    dates[0], dates[-1] + pd.Timedelta(days=1)))


if __name__ == "__main__":
    unittest.main()
