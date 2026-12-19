# Weekly Seasonal Naive

Run `python train_models.py` to calibrate intervals through the last feature date. Use `python train_models.py --cutoff YYYY-MM-DD` to calibrate through an earlier date. The resulting JSON replaces the previous calibration.

The point forecast repeats the last seven observed days. Day 8 repeats day 1, and every later week repeats the same observed week. A series needs seven consecutive days ending at the forecast origin.

Calibration uses three chronological 30-day held-out windows ending at the cutoff. For each eligible series and window, the error is actual demand minus the forecast made at that window's origin. The script pools signed errors by lead day and record origin, then stores their 10th and 90th percentiles. The forecast adds these offsets to the seasonal point prediction. Offsets are constrained around zero to keep P10 ≤ P50 ≤ P90, and the lower bound is clipped at zero.

P50 is the seasonal point forecast. These empirical intervals are approximate and may be wide or narrow for individual series. For each backtest fold, recalibrate using only windows ending at or before that fold's origin. The saved final-cutoff calibration cannot be used for earlier folds.

Use `predict_seasonal_naive(history, origin, horizon, calibration)` in `train_models.py` with one daily series at a time. Supply its RecordOrigin column to select the matching calibration group. Attach the series identifiers to the returned forecast when exporting multiple series.
