# Future forecasts

Run `python forecasting.py` from the project root. LightGBM must be installed. For the project-local installation in PowerShell, first set `$env:PYTHONPATH = (Resolve-Path .deps).Path`.

The default origin is the last validated feature date. Use `--origin YYYY-MM-DD` to select an available date. Saved models and seasonal calibration must have cutoffs no later than that origin.

LightGBM predicts each lead directly using the same historical snapshot at the origin, the lead day and the target-date calendar. Lags and rolling means never use observations after the origin. The 14-day export contains the first 14 days of the 30-day forecast. Seasonal Naive repeats the last observed week and applies saved historical error offsets.

Series need seven consecutive days through the origin. The exporter counts short histories in `forecast_summary.json`. Original UCI transactions have fictional store assignments, and generated transactions remain separately labeled by RecordOrigin.

The full pipeline trains on all eligible series at its selected historical origins. Unseen product codes are treated as missing categories. Review the backtest results and forecast summary before using these forecasts for inventory decisions. Seasonal intervals can have zero width for sparse demand.

CSV rows identify the forecast origin, target date, lead, horizon, model and record origin. Quantiles are nonnegative and ordered. Raw LightGBM crossing counts are recorded in the summary.
