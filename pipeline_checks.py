"""Read-only source and feature integrity checks for the system test."""

import csv
import hashlib
import math
from itertools import zip_longest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from features import FEATURE_DIR, PROCESSED_DIR, PROJECT_DIR, load_daily_sales, validate_export
from generate_synthetic_data import SOURCE_COLUMNS


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes():
    paths = [PROJECT_DIR / "online_retail_II.xlsx", PROJECT_DIR / "data/raw/online_retail_II.xlsx",
             PROCESSED_DIR / "online_retail_II_clean.xlsx", PROCESSED_DIR / "synthetic_retail.csv",
             PROCESSED_DIR / "synthetic_store_demand.csv", PROCESSED_DIR / "product_category_map.csv",
             FEATURE_DIR / "forecasting_features.csv"]
    return {str(path.relative_to(PROJECT_DIR)): file_hash(path) for path in paths}


def same_value(column, expected, actual):
    if expected is None:
        return actual == ""
    if column in ("Quantity", "UnitPrice", "Revenue"):
        return math.isclose(float(expected), float(actual), rel_tol=1e-10, abs_tol=1e-8)
    if column == "InvoiceDate":
        return pd.Timestamp(expected) == pd.Timestamp(actual)
    return str(expected) == actual


def check_transactions():
    """Compare every original master line with the cleaned workbook."""
    workbook = load_workbook(PROCESSED_DIR / "online_retail_II_clean.xlsx", read_only=True, data_only=True)
    count = 0
    try:
        if workbook.sheetnames != ["retail_clean"]:
            raise ValueError("Unexpected cleaned workbook sheets.")
        rows = workbook.active.iter_rows(values_only=True)
        if list(next(rows)) != SOURCE_COLUMNS:
            raise ValueError("Unexpected cleaned workbook columns.")
        with (PROCESSED_DIR / "synthetic_retail.csv").open(encoding="utf-8", newline="") as file:
            for row_number, (original, master) in enumerate(zip_longest(rows, csv.DictReader(file)), start=2):
                if original is None or master is None:
                    raise ValueError("Original and master row counts differ.")
                if master["TransactionRowID"] != f"retail_clean:R{row_number:07}":
                    raise ValueError("Unexpected or duplicate original row ID.")
                if master["RecordOrigin"] != "original" or master["IsSyntheticTransaction"] != "False":
                    raise ValueError("Original transaction mislabeled.")
                for column, value in zip(SOURCE_COLUMNS, original):
                    if not same_value(column, value, master[column]):
                        raise ValueError(f"Original field changed at row {row_number}, column {column}.")
                count += 1
    finally:
        workbook.close()
    simulated = 0
    with (PROCESSED_DIR / "synthetic_store_demand.csv").open(encoding="utf-8", newline="") as file:
        for simulated, row in enumerate(csv.DictReader(file), start=1):
            if (row["TransactionRowID"] != f"SIM:{simulated:09}" or row["RecordOrigin"] != "synthetic" or
                    row["IsSyntheticTransaction"] != "True"):
                raise ValueError("Invalid or duplicate synthetic row ID or origin.")
    return {"OriginalRowsCompared": count, "SyntheticRowsChecked": simulated}


def check_features():
    """Validate the exported feature rows and reconcile gross demand to source."""
    sales, audit, _, source_rows = load_daily_sales()
    source_units = sales.groupby("RecordOrigin")["DailyDemand"].sum().to_dict()
    result = validate_export(FEATURE_DIR / "forecasting_features.csv")
    feature_units = {}
    for chunk in pd.read_csv(FEATURE_DIR / "forecasting_features.csv",
                             usecols=["RecordOrigin", "IsSyntheticTransaction", "DailyDemand"],
                             chunksize=250_000):
        if not chunk["IsSyntheticTransaction"].eq(chunk["RecordOrigin"].eq("synthetic")).all():
            raise ValueError("Feature origin flags disagree.")
        for origin, units in chunk.groupby("RecordOrigin")["DailyDemand"].sum().items():
            feature_units[origin] = feature_units.get(origin, 0) + units
    if source_units != feature_units:
        raise ValueError("Feature demand does not reconcile with source sales.")
    result.update(SourceRows=source_rows, ExcludedLines=int(audit["LineCount"].sum()), DemandByOrigin=feature_units)
    return result
