# Temporal leakage and forecast diagnostics

## Findings

The original backtest is not strictly out of time for synthetic data or inferred categories. The forecast features themselves use history through the origin.

- `generate_store_demand.build_category_map` counts descriptions across the entire master file. A later description can change an earlier product's category, and the map includes products first seen after a fold cutoff.
- `historical_patterns` uses all dates to calculate category weekday rates, product line weights, mean quantities and prices. `write_simulation` then uses those values throughout the synthetic history. The original simulation therefore incorporates validation-period information.
- `iter_forecasting_transactions` joins the full map, and `features.py` exports the resulting categories and simulated demand. The old backtest consumes that export.

## Forecast diagnostics

The first fold was reproduced with its existing full-data training configuration. Diagnostics score a deterministic 2% series sample. They do not replace the full backtest.

| 30-day sample | Original | Synthetic |
|---|---:|---:|
| Actual zero demand | 96.72% | 99.45% |
| LightGBM P50 zero | 100% | 100% |
| LightGBM WAPE | 100% | 100% |

The reproduced fold selected 1, 1 and 106 trees for P10, P50 and P90. P50 forecasts zero throughout the sample. With so many zeros, a zero conditional median can be a valid quantile prediction. It still misses positive sales and gives 100% WAPE. The sample's positive-day P50 MAE was 11.55 units for original records and 11.12 for synthetic records. This is evidence of sparse-demand behavior, not proof that every conditional segment has a zero median.

Seasonal Naive pools signed errors by lead day and record origin. In the diagnostic sample, zero residuals ranged from 92.81% to 97.24% for original records and 98.29% to 99.25% for synthetic records. Both empirical error quantiles were zero at every lead. The saved full calibration also has zero offsets at every lead. Adding zero offsets produces zero-width intervals. The clipping and ordering rules are not the cause of those zero offsets. Missing origin groups raise an error, and there is no automatic fallback to a wider interval. High coverage is largely driven by zero actuals.

No future actuals were used in the diagnostic forecast features. The checks found no evidence of a lag or interval-indexing bug in the paths tested. They do not establish conditional quantile calibration.

## Corrections prepared

`prepare_fold_data.py` fits the category map and simulation statistics using master rows through each training cutoff. It generates a separate seeded scenario through the validation end. New products absent from the map use Other. Original records remain unchanged.

Prepared fold directories under `data/processed/folds/` have cutoffs 2011-09-10, 2011-10-10 and 2011-11-09. Each contains its map, synthetic transactions and a manifest. Generated validation demand is a simulation using training-only parameters. It is not observed UCI demand.

`FoldDailySource` and the opt-in `causal_backtesting.py` runner use those artifacts with original daily demand. The existing model objectives, parameters and interval method are unchanged. The runner passed a small three-fold fixture test. The full causal backtest has not been run. Existing models, forecasts and reports still reflect the earlier data.

## Files affected

- New `prepare_fold_data.py` and `causal_backtesting.py` prepare and consume the cutoff-specific inputs.
- `train_models.py` and `backtesting.py` accept the fold data source and a shared first training origin. Their model settings are unchanged.
- New `diagnose_forecasting.py` reproduces the first fold for focused diagnostics.
- Any later interval correction would affect `train_models.py` and its backtesting callers. A LightGBM change would also affect `disk_training.py`. Neither correction has been applied.

## Proposed next steps for approval

1. Run the opt-in causal backtest to a new output directory. Compare original and synthetic metrics with the previous reports. Expect changes in category membership and simulated demand.
2. Review zero frequency, positive-day errors and pinball loss by segment before changing LightGBM. A median need not be positive to be correct. Any change to the target, features or training objective should be evaluated on chronological folds.
3. Test training-only interval calibration by a small number of demand-frequency groups with a documented pooled fallback for insufficient history. Check coverage, width and positive-day coverage. Discrete sparse demand can still produce zero-width quantiles.
4. If causal results are accepted, rebuild final models and forecasts using the approved cutoff-specific preparation. Preserve the previous outputs for comparison.

## Verification needed

- Change or append future source rows and confirm fitted maps, simulation rates and historical generated rows stay unchanged for the same cutoff and seed.
- Check each fold's map and simulation fit cutoff, unknown-product handling, synthetic IDs and origin flags.
- Verify chronological splits, unchanged original values, identical evaluation dates and all required metrics and horizons.
- Compare repeated causal runs and examine interval coverage and width on zero and positive actuals.

The mapping/rate future-row test, fold-source replacement test and small end-to-end causal test passed. All 14 automated tests passed. The full causal run and model or interval changes await approval.

Diagnostic tables are in `outputs/diagnostics/`. The segment table uses the existing retrospective data and a 2% diagnostic sample.
