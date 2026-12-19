# LightGBM quantiles

The full pipeline trains global P10, P50 and P90 models on all eligible series at five historical origins spaced 84 days apart, plus an inner chronological holdout. It uses 30 direct leads per origin. The holdout selects tree counts, followed by refitting through the training cutoff.

Run `python run_pipeline.py --mode all` to test and rebuild the full system. For the project-local LightGBM installation in PowerShell, first set `$env:PYTHONPATH = (Resolve-Path .deps).Path`. The older `python train_models.py --model lightgbm` command still uses the in-memory series sample.

Disk-backed training uses float32 records, two threads, deterministic LightGBM settings and a memory guard. Store, product, category and record origin are categorical. Unseen identifiers become missing categories at prediction time.

Predictions are clipped at zero and crossed bounds are moved outward around P50. Raw crossing counts are reported in the forecast summary and fold diagnostics. Sparse demand can yield a zero median and poorly calibrated intervals. Review backtesting results before inventory use.
