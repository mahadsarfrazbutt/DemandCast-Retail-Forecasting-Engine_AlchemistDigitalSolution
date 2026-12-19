# Daily demand features

Run `python features.py` from the project root to rebuild the outputs. The script stages files before replacing the generated outputs. The CSV is large, so read it in chunks.

## Demand and active dates

DailyDemand is gross positive sales quantity. Lines with a cancellation invoice prefix, negative quantity, nonpositive quantity or price, missing sale values, or missing identifiers are excluded from demand. The original files remain unchanged. `demand_exclusions.csv` records excluded line counts and signed quantities by day, store, product, origin and reason. Cancellation takes precedence over return to avoid counting a line twice.

TransactionRowID must be unique across inputs. Separate rows with distinct IDs are retained even when their other fields match. Unknown store or product IDs and duplicate row IDs stop the build for review.

Each series starts on its first eligible sale and continues to the last input date. Days without eligible sales are zero. No product availability or closure records are available, so continuing a series assumes it remains available. One-sale-day series are retained and counted in the validation summary. No dates are created before the first eligible sale.

The row key is Date, StoreID, StockCode and RecordOrigin. Origin is needed because original UCI transactions and generated transactions can share a store-product-date. Store IDs on original rows are fictional. Categories are inferred from descriptions.

## Features and forecast origins

DayOfWeek runs from Monday 0 to Sunday 6. DemandLag7, DemandLag14 and DemandLag28 use the corresponding earlier calendar day. RollingMean7 and RollingMean28 use only days before Date, with shorter windows at the start of a series. Unavailable lags and the first rolling value are blank by design.

Promotion schedules are fictional and do not establish historical promotional effects, so no promotion feature is included. The daily table has no forecast horizon. For direct multi-horizon training, construct examples at each forecast origin using only the history available then, and add LeadDay and the target-date calendar. Do not use later target-date lag or rolling values for forecasts made at an earlier origin.

The export validator checks dates, identifiers, uniqueness, continuity, nonnegative demand, calendar fields and lag/rolling alignment in chunks. `feature_validation.json` records build counts.
