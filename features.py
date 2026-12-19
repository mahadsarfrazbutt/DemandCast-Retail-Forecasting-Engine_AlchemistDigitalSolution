"""Prepare and validate daily demand features from the labeled retail sources."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from generate_store_demand import iter_forecasting_transactions


PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FEATURE_DIR = PROJECT_DIR / "data" / "features"
SERIES_KEYS = ["StoreID", "StockCode", "ProductCategory", "RecordOrigin",
               "IsSyntheticTransaction"]
LAGS = [7, 14, 28]
SERIES_BATCH_SIZE = 500


def load_daily_sales():
    """Aggregate sales and audit excluded lines without altering source files."""
    mapping = pd.read_csv(PROCESSED_DIR / "product_category_map.csv", dtype={"StockCode": "string"})
    stores = pd.read_csv(PROCESSED_DIR / "stores.csv", dtype={"StoreID": "string"})
    if mapping["StockCode"].duplicated().any() or stores["StoreID"].duplicated().any():
        raise ValueError("Duplicate product or store mapping.")
    known_products = set(mapping["StockCode"])
    known_stores = set(stores["StoreID"])
    seen_ids = set()
    sales_parts = []
    audit_parts = []
    last_day = None
    total_rows = 0

    for chunk in iter_forecasting_transactions():
        total_rows += len(chunk)
        if chunk["TransactionRowID"].isna().any():
            raise ValueError("Missing transaction row ID.")
        ids = set(chunk["TransactionRowID"])
        if len(ids) != len(chunk) or seen_ids.intersection(ids):
            raise ValueError("Duplicate transaction row ID. Review the source before continuing.")
        seen_ids.update(ids)

        chunk["Date"] = pd.to_datetime(chunk["InvoiceDate"], errors="raise").dt.normalize()
        if chunk["Date"].isna().any():
            raise ValueError("Missing transaction date.")
        day = chunk["Date"].max()
        last_day = day if last_day is None else max(last_day, day)
        missing_key = chunk[["StoreID", "StockCode", "InvoiceNo", "RecordOrigin",
                             "IsSyntheticTransaction"]].isna().any(axis=1)
        unknown_key = (~chunk["StoreID"].isin(known_stores) |
                       ~chunk["StockCode"].isin(known_products))
        if (unknown_key & ~missing_key).any():
            raise ValueError("Unknown store or product. Update the mapping before continuing.")
        if not chunk["RecordOrigin"].dropna().isin(["original", "synthetic"]).all():
            raise ValueError("Unexpected record origin.")
        origin_mismatch = chunk["IsSyntheticTransaction"].ne(chunk["RecordOrigin"].eq("synthetic"))
        if origin_mismatch.fillna(False).any():
            raise ValueError("Record origin and synthetic flag disagree.")

        # Reasons are exclusive. A cancellation with a negative quantity is counted once.
        cancelled = chunk["InvoiceNo"].str.upper().str.startswith("C", na=False)
        returned = chunk["Quantity"].lt(0)
        invalid_sale = (chunk["Quantity"].isna() | chunk["UnitPrice"].isna() |
                        chunk["Quantity"].le(0) | chunk["UnitPrice"].le(0))
        chunk["Reason"] = np.select(
            [missing_key, cancelled, returned, invalid_sale],
            ["missing_identifier", "cancelled", "returned", "nonpositive_or_missing_sale"],
            default="sale")
        sales = chunk.loc[chunk["Reason"].eq("sale")]
        if not sales.empty:
            sales_parts.append(sales.groupby(["Date"] + SERIES_KEYS, observed=True, as_index=False)
                               .agg(DailyDemand=("Quantity", "sum")))
        excluded = chunk.loc[chunk["Reason"].ne("sale")].copy()
        if not excluded.empty:
            # Missing identifiers remain visible in the audit under blank keys.
            excluded["Quantity"] = excluded["Quantity"].fillna(0)
            audit_parts.append(excluded.groupby(["Date", "StoreID", "StockCode", "RecordOrigin", "Reason"],
                                                observed=True, dropna=False, as_index=False)
                               .agg(LineCount=("Quantity", "size"), Quantity=("Quantity", "sum")))

    if not sales_parts:
        raise ValueError("No eligible positive sales found.")
    sales = (pd.concat(sales_parts, ignore_index=True)
             .groupby(["Date"] + SERIES_KEYS, observed=True, as_index=False)
             .agg(DailyDemand=("DailyDemand", "sum")))
    if audit_parts:
        audit = (pd.concat(audit_parts, ignore_index=True)
                 .groupby(["Date", "StoreID", "StockCode", "RecordOrigin", "Reason"],
                          observed=True, dropna=False, as_index=False)
                 .agg(LineCount=("LineCount", "sum"), Quantity=("Quantity", "sum")))
    else:
        audit = pd.DataFrame(columns=["Date", "StoreID", "StockCode", "RecordOrigin",
                                      "Reason", "LineCount", "Quantity"])
    return sales, audit, last_day, total_rows


def validate_series(frame):
    """Check calendar continuity, demand, and lag/rolling alignment independently."""
    if frame[SERIES_KEYS + ["Date", "DailyDemand"]].isna().any().any():
        raise ValueError("Missing essential feature values.")
    if frame["Date"].duplicated().any() or not frame["Date"].diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError("Duplicate or nonconsecutive dates in a series.")
    values = frame["DailyDemand"].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Demand must be finite and nonnegative.")
    for lag in LAGS:
        expected = np.full(len(values), np.nan, dtype="float32")
        if len(values) > lag:
            expected[lag:] = values[:-lag]
        if not np.allclose(frame[f"DemandLag{lag}"], expected, equal_nan=True):
            raise ValueError(f"Incorrect lag {lag}.")
    # Check each rolling window against raw values strictly before the target date.
    for window in (7, 28):
        cumulative = np.concatenate(([0.0], np.cumsum(values, dtype="float64")))
        positions = np.arange(len(values))
        starts = np.maximum(positions - window, 0)
        expected = np.full(len(values), np.nan)
        expected[1:] = ((cumulative[positions[1:]] - cumulative[starts[1:]]) /
                        (positions[1:] - starts[1:]))
        if not np.allclose(frame[f"RollingMean{window}"], expected, rtol=1e-5, equal_nan=True):
            raise ValueError(f"Incorrect historical rolling mean {window}.")


def make_feature_batch(sales, last_day):
    """Expand a bounded set of series, then calculate features within its boundaries."""
    metadata = sales.groupby("SeriesNumber", sort=True).agg(
        FirstDay=("Date", "min"), SalesDays=("Date", "size"))
    identities = sales.drop_duplicates("SeriesNumber").set_index("SeriesNumber")
    metadata = metadata.join(identities[SERIES_KEYS])
    first = metadata["FirstDay"].to_numpy(dtype="datetime64[D]")
    lengths = (np.datetime64(last_day.date(), "D") - first).astype("int64") + 1
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    series_index = np.repeat(np.arange(len(metadata)), lengths)
    positions = np.arange(lengths.sum())
    offsets = positions - starts[series_index]
    dates = first[series_index] + offsets.astype("timedelta64[D]")
    demand = np.zeros(len(positions), dtype="float32")
    local_series = sales["SeriesNumber"].to_numpy() - metadata.index[0]
    sale_offsets = (sales["Date"].to_numpy(dtype="datetime64[D]") - first[local_series]).astype("int64")
    demand[starts[local_series] + sale_offsets] = sales["DailyDemand"].to_numpy(dtype="float32")

    frame = pd.DataFrame({"Date": dates, "DailyDemand": demand})
    for key in SERIES_KEYS:
        frame[key] = metadata[key].to_numpy()[series_index]
    frame["DayOfWeek"] = frame["Date"].dt.dayofweek.astype("int8")
    frame["Month"] = frame["Date"].dt.month.astype("int8")
    frame["DayOfMonth"] = frame["Date"].dt.day.astype("int8")
    frame["IsWeekend"] = frame["DayOfWeek"].ge(5)
    for lag in LAGS:
        values = np.full(len(positions), np.nan, dtype="float32")
        valid = offsets >= lag
        values[valid] = demand[positions[valid] - lag]
        frame[f"DemandLag{lag}"] = values

    # Prefix sums allow a shifted rolling mean without crossing series boundaries.
    cumulative = np.concatenate(([0.0], np.cumsum(demand, dtype="float64")))
    for window in (7, 28):
        counts = np.minimum(offsets, window)
        values = np.full(len(positions), np.nan, dtype="float32")
        valid = counts > 0
        values[valid] = ((cumulative[positions[valid]] - cumulative[positions[valid] - counts[valid]])
                         / counts[valid])
        frame[f"RollingMean{window}"] = values

    # Independently check the first, middle and last series in every batch.
    for index in sorted({0, len(metadata) // 2, len(metadata) - 1}):
        validate_series(frame.iloc[starts[index]:starts[index] + lengths[index]])
    if not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError("Demand must be finite and nonnegative.")
    return frame, int(metadata["SalesDays"].lt(2).sum())


def write_features(sales, last_day, path):
    """Write bounded series batches to a new staging file."""
    sales = sales.copy()
    sales["SeriesNumber"] = sales.groupby(SERIES_KEYS, observed=True, sort=True).ngroup()
    rows = 0
    series_count = 0
    short_series = 0
    for _, group in sales.groupby(sales["SeriesNumber"] // SERIES_BATCH_SIZE, sort=True):
        batch, short = make_feature_batch(group, last_day)
        series_count += group["SeriesNumber"].nunique()
        short_series += short
        batch.to_csv(path, mode="w" if rows == 0 else "a", header=rows == 0,
                     index=False, date_format="%Y-%m-%d")
        rows += len(batch)
    return {"feature_rows": rows, "active_series": series_count,
            "series_with_one_sales_day": short_series}


def validate_export(path):
    """Read the CSV in chunks and verify every row, including chunk boundaries."""
    tail = None
    last_key = None
    seen_series = set()
    total = 0
    numeric = ["DailyDemand"] + [f"DemandLag{lag}" for lag in LAGS] + ["RollingMean7", "RollingMean28"]
    types = {column: "float32" for column in numeric}
    types.update({key: "string" for key in SERIES_KEYS if key != "IsSyntheticTransaction"})
    for chunk in pd.read_csv(path, dtype=types, chunksize=100_000):
        chunk["Date"] = pd.to_datetime(chunk["Date"], format="%Y-%m-%d", errors="raise")
        if chunk[SERIES_KEYS + ["Date", "DailyDemand"]].isna().any().any():
            raise ValueError("Missing essential values in exported CSV.")
        changes = chunk[SERIES_KEYS].ne(chunk[SERIES_KEYS].shift()).any(axis=1)
        for key in chunk.loc[changes, SERIES_KEYS].itertuples(index=False, name=None):
            if key != last_key:
                if key in seen_series:
                    raise ValueError("A series appears in multiple blocks.")
                seen_series.add(key)
                last_key = key

        combined = chunk if tail is None else pd.concat([tail, chunk], ignore_index=True)
        skip = 0 if tail is None else len(tail)
        key_changes = combined[SERIES_KEYS].ne(combined[SERIES_KEYS].shift()).any(axis=1).to_numpy()
        key_changes[0] = True
        positions = np.arange(len(combined))
        starts = np.maximum.accumulate(np.where(key_changes, positions, 0))
        offsets = positions - starts
        dates = combined["Date"].to_numpy(dtype="datetime64[D]")
        if np.any((dates[1:] - dates[:-1] != np.timedelta64(1, "D")) & ~key_changes[1:]):
            raise ValueError("Duplicate or missing daily date in exported series.")
        demand = combined["DailyDemand"].to_numpy()
        if not np.isfinite(demand).all() or (demand < 0).any():
            raise ValueError("Invalid exported demand.")
        current = positions >= skip
        for lag in LAGS:
            expected = np.full(len(combined), np.nan, dtype="float32")
            valid = offsets >= lag
            expected[valid] = demand[positions[valid] - lag]
            if not np.allclose(combined.loc[current, f"DemandLag{lag}"], expected[current], equal_nan=True):
                raise ValueError(f"Exported lag {lag} is misaligned.")
        cumulative = np.concatenate(([0.0], np.cumsum(demand, dtype="float64")))
        for window in (7, 28):
            counts = np.minimum(offsets, window)
            valid = counts > 0
            expected = np.full(len(combined), np.nan)
            expected[valid] = ((cumulative[positions[valid]] - cumulative[positions[valid] - counts[valid]])
                               / counts[valid])
            if not np.allclose(combined.loc[current, f"RollingMean{window}"], expected[current],
                               rtol=1e-5, atol=1e-6, equal_nan=True):
                raise ValueError(f"Exported rolling mean {window} is misaligned.")
        calendar = chunk["Date"].dt
        if not (chunk["DayOfWeek"].eq(calendar.dayofweek) & chunk["Month"].eq(calendar.month) &
                chunk["DayOfMonth"].eq(calendar.day) & chunk["IsWeekend"].eq(calendar.dayofweek >= 5)).all():
            raise ValueError("Incorrect exported calendar features.")
        total += len(chunk)
        tail = combined.tail(max(LAGS)).copy()
    return {"validated_rows": total, "validated_series": len(seen_series)}


def main():
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    sales, audit, last_day, source_rows = load_daily_sales()
    with TemporaryDirectory(prefix=".features-", dir=FEATURE_DIR) as temporary:
        staging = Path(temporary)
        summary = write_features(sales, last_day, staging / "forecasting_features.csv")
        summary.update(validate_export(staging / "forecasting_features.csv"))
        summary.update({"source_rows": source_rows, "sales_units": int(sales["DailyDemand"].sum()),
                        "excluded_lines": int(audit["LineCount"].sum()),
                        "last_date": str(last_day.date()), "validation": "passed"})
        audit.to_csv(staging / "demand_exclusions.csv", index=False, date_format="%Y-%m-%d")
        (staging / "feature_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for name in ("forecasting_features.csv", "demand_exclusions.csv", "feature_validation.json"):
            (staging / name).replace(FEATURE_DIR / name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
