# System testing

Run `python run_pipeline.py --mode dev`, then `python run_pipeline.py --mode full`. Use `python run_pipeline.py --mode full --verify-previous` to compare the repeated full outputs with the first run. For the local LightGBM installation, set `$env:PYTHONPATH = (Resolve-Path .deps).Path` in PowerShell first.

The development run uses a deterministic 0.5% series subset, one fold and 12 boosting rounds. The full run uses all eligible series, three folds, both horizons and all three quantiles. Training uses historical origins spaced 84 days apart and an inner 30-day holdout. Each origin supplies all 30 direct leads. This limits repeated examples while retaining all eligible series at each origin.

The full runs produced identical SHA-256 hashes for all 11 model, forecast and report files. Timing and memory measurements naturally differ between runs. Results are in `outputs/testing/performance_full.json` and `performance_full_repeat.json`.

Source checks compare original fields with the cleaned workbook, verify row IDs and origin labels, and recheck input hashes. Feature checks verify historical alignment and reconcile demand by origin.

The feature and model code excludes future actual demand from forecast inputs. The existing synthetic transaction generator was calibrated on the full historical period, and the inferred category map uses the full source descriptions. Strict out-of-time simulation would require fold-specific calibration and an as-of category mapping. Synthetic backtest results remain retrospective.

LightGBM's median has 100% WAPE in the full backtest. Seasonal Naive intervals have zero mean width. High coverage alone is misleading for this sparse dataset. These forecasts need further evaluation before inventory use.
