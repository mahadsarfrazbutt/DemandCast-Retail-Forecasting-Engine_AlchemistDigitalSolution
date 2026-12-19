# Synthetic demand and categories

`product_category_map.csv` maps each StockCode to one inferred ProductCategory. The generator uses the most frequent nonmissing description for each code, breaking ties alphabetically. Ordered keyword rules assign broad categories and unmatched products become Other. These categories are inferred and may contain mistakes. They are not UCI fields.

`synthetic_store_demand.csv` contains new simulated sales lines only. Original files remain unchanged. The generator estimates average positive, non-cancelled sales-line counts by category and weekday over the full historical period. It samples new lines using those rates, a fixed 15% simulation scale, and fictional store factors. Each store has a level, a preferred weekday and a preference for a subset of categories. Product sampling weights reflect observed line counts within each category. Quantities are Poisson draws around each product's mean positive quantity, with a minimum of one. Prices use the product's mean positive-sale price. Dates are daily and IDs use the `SIM:` prefix. Seed 42 makes the draws reproducible.

The original master already assigns invoices to fictional stores. These assignments have no observed store-level meaning. The new profiles are assumptions, and their effects are simulated. The full-period calibration makes the simulation suitable for a retrospective demonstration. For strict out-of-time simulation, estimate its rates using only data available at each training cutoff.

`iter_forecasting_transactions()` in `generate_store_demand.py` yields a combined view in chunks. Original lines retain `IsSyntheticTransaction=False` and `RecordOrigin=original`. New lines have `True` and `synthetic`. The view joins the category map without duplicating rows. Keep origin in aggregation, training and evaluation. Combined totals include additional simulated sales and must be labeled as simulated scenarios. Do not report them as observed demand. Existing StoreIDs on original lines remain fictional.

To generate the files in a fresh copy, run `python generate_store_demand.py` from the project root. The script refuses to overwrite existing outputs.
