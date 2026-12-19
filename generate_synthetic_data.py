"""Enrich cleaned retail lines with reproducible, simulated operations data."""

from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import math
import random
from tempfile import TemporaryDirectory

import pandas as pd
from openpyxl import load_workbook


# Configuration
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
INPUT_FILE = OUTPUT_DIR / "online_retail_II_clean.xlsx"
SEED = 42
STORE_COUNT = 12
SUPPLIER_COUNT = 20
PROMOTION_CYCLE_DAYS = 90
PROMOTION_LENGTH_DAYS = 10
CHUNK_SIZE = 25_000

SOURCE_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
    "UnitPrice", "CustomerID", "Country", "DayofWeek", "Quarter", "Revenue",
]
EXTRA_COLUMNS = [
    "TransactionRowID", "SourceSheet", "StoreID", "SupplierID", "PromotionID",
    "RecordOrigin", "IsSyntheticTransaction", "IsSyntheticStoreAssignment",
    "IsSyntheticSupplierAssignment", "IsSyntheticPromotionAssignment",
]
OUTPUT_NAMES = [
    "synthetic_retail.csv", "stores.csv", "suppliers.csv",
    "product_supplier_map.csv", "promotions.csv", "synthetic_data_audit.csv",
]


def stable_number(namespace, value):
    """Keep assignments stable across Python processes."""
    key = f"{SEED}\0{namespace}\0{value}".encode("utf-8")
    return int.from_bytes(sha256(key).digest()[:8], "big")


def source_rows():
    """Yield retained rows with their original sheet and Excel row number."""
    workbook = load_workbook(INPUT_FILE, read_only=True, data_only=True)
    multiple_sheets = len(workbook.sheetnames) > 1
    previous_rows = set()
    try:
        for sheet in workbook:
            rows = sheet.iter_rows(values_only=True)
            headers = list(next(rows, ()))
            if headers != SOURCE_COLUMNS:
                raise ValueError(f"Unexpected schema in sheet {sheet.title!r}: {headers}")
            current_rows = set()
            for row_number, row in enumerate(rows, start=2):
                if all(value is None for value in row):
                    continue
                # Compare full source values only against earlier sheets.
                # Repeated rows within the same sheet are retained.
                overlap = multiple_sheets and row in previous_rows
                if multiple_sheets:
                    current_rows.add(row)
                yield sheet.title, row_number, row, overlap
            if multiple_sheets:
                previous_rows.update(current_rows)
    finally:
        workbook.close()


def inspect_source():
    """Collect only the keys and invoice information needed for enrichment."""
    sheet_counts = Counter()
    invoices = {}
    products = set()
    quantity_total = 0
    revenue_total = 0.0
    cancellations = 0
    negative_quantities = 0
    for sheet, _, row, overlap in source_rows():
        sheet_counts[(sheet, "source")] += 1
        if overlap:
            sheet_counts[(sheet, "overlap")] += 1
            continue
        invoice, product, _, quantity, timestamp, price, _, _, _, _, revenue = row
        if invoice is None or product is None or not isinstance(timestamp, datetime):
            raise ValueError(f"Missing key or invalid date in {sheet}: {invoice!r}")
        invoice, product = str(invoice), str(product)
        day = timestamp.date()
        eligible = not invoice.startswith("C") and quantity > 0 and price > 0
        if invoice not in invoices:
            invoices[invoice] = [day, day, eligible]
        else:
            info = invoices[invoice]
            info[0] = min(info[0], day)
            info[1] = max(info[1], day)
            info[2] = info[2] and eligible
        products.add(product)
        quantity_total += quantity
        revenue_total += revenue
        cancellations += invoice.startswith("C")
        negative_quantities += quantity < 0
    if not invoices:
        raise ValueError("The workbook contains no retained transactions.")
    return (sheet_counts, invoices, products, quantity_total, revenue_total,
            cancellations, negative_quantities)


def make_references(invoices, products):
    if min(STORE_COUNT, SUPPLIER_COUNT, PROMOTION_LENGTH_DAYS, CHUNK_SIZE) < 1:
        raise ValueError("Counts and lengths must be positive.")
    if PROMOTION_CYCLE_DAYS < PROMOTION_LENGTH_DAYS:
        raise ValueError("Promotion cycle must be at least the promotion length.")

    store_types = ["Urban", "Suburban", "Outlet", "Flagship"]
    stores = pd.DataFrame([
        (f"ST{i:03}", f"Fictional Store {i:03}",
         store_types[(i - 1) % len(store_types)], f"Simulated Region {(i - 1) % 4 + 1}")
        for i in range(1, STORE_COUNT + 1)
    ], columns=["StoreID", "StoreName", "StoreType", "StoreRegion"])
    supplier_types = ["General", "Specialist", "Wholesale"]
    suppliers = pd.DataFrame([
        (f"SUP{i:03}", f"Fictional Supplier {i:03}",
         supplier_types[(i - 1) % len(supplier_types)])
        for i in range(1, SUPPLIER_COUNT + 1)
    ], columns=["SupplierID", "SupplierName", "SupplierType"])
    store_ids = stores["StoreID"].tolist()
    supplier_ids = suppliers["SupplierID"].tolist()
    invoice_store = {
        invoice: store_ids[stable_number("store", invoice) % STORE_COUNT]
        for invoice in invoices
    }
    product_supplier = {
        product: supplier_ids[stable_number("supplier", product) % SUPPLIER_COUNT]
        for product in sorted(products)
    }
    product_map = pd.DataFrame(product_supplier.items(), columns=["StockCode", "SupplierID"])

    first_day = min(info[0] for info in invoices.values())
    last_day = max(info[1] for info in invoices.values())
    rng = random.Random(SEED)
    promotion_rows = []
    schedules = {store: [] for store in store_ids}
    promotion_types = ["Seasonal", "Clearance", "General discount"]
    for store in store_ids:
        start = first_day + timedelta(days=rng.randrange(PROMOTION_CYCLE_DAYS))
        while start <= last_day:
            end = min(start + timedelta(days=PROMOTION_LENGTH_DAYS - 1), last_day)
            promotion_id = f"PR{len(promotion_rows) + 1:06}"
            promotion_rows.append((promotion_id, store, rng.choice(promotion_types),
                                   rng.choice([0.05, 0.10, 0.15, 0.20, 0.25, 0.30]),
                                   start, end))
            schedules[store].append((start, end, promotion_id))
            start += timedelta(days=PROMOTION_CYCLE_DAYS)
    promotions = pd.DataFrame(promotion_rows, columns=[
        "PromotionID", "StoreID", "PromotionType", "DiscountRate", "StartDate", "EndDate",
    ])
    invoice_promotion = {}
    for invoice, (start, end, eligible) in invoices.items():
        matches = [
            promotion_id for promo_start, promo_end, promotion_id
            in schedules[invoice_store[invoice]]
            if eligible and promo_start <= start and end <= promo_end
        ]
        if len(matches) > 1:
            raise ValueError("Overlapping promotions found.")
        invoice_promotion[invoice] = matches[0] if matches else None
    return stores, suppliers, product_map, promotions, invoice_store, product_supplier, invoice_promotion


def write_master(path, invoice_store, product_supplier, invoice_promotion):
    """Write bounded batches to a new staging file, preserving source lines."""
    batch = []
    written = 0
    quantity_total = 0
    revenue_total = 0.0
    promoted_rows = 0
    cancellations = 0
    negative_quantities = 0

    def flush():
        nonlocal written
        if batch:
            frame = pd.DataFrame(batch, columns=SOURCE_COLUMNS + EXTRA_COLUMNS)
            frame.to_csv(path, mode="w" if written == 0 else "a",
                         header=written == 0, index=False, encoding="utf-8",
                         date_format="%Y-%m-%d %H:%M:%S")
            written += len(batch)
            batch.clear()

    for sheet, row_number, row, overlap in source_rows():
        # Source sheet names and Excel row numbers together identify a line.
        if overlap:
            continue
        invoice, product = str(row[0]), str(row[1])
        promotion = invoice_promotion[invoice]
        row_id = f"{sheet}:R{row_number:07}"
        batch.append((*row, row_id, sheet, invoice_store[invoice], product_supplier[product],
                      promotion, "original", False, True, True, promotion is not None))
        quantity_total += row[3]
        revenue_total += row[10]
        promoted_rows += promotion is not None
        cancellations += invoice.startswith("C")
        negative_quantities += row[3] < 0
        if len(batch) >= CHUNK_SIZE:
            flush()
    flush()
    return written, quantity_total, revenue_total, promoted_rows, cancellations, negative_quantities


def main():
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(INPUT_FILE)
    (sheet_counts, invoices, products, source_quantity, source_revenue,
     source_cancellations, source_negative) = inspect_source()
    (stores, suppliers, product_map, promotions, invoice_store,
     product_supplier, invoice_promotion) = make_references(invoices, products)

    # Stage every output before replacing any destination file.
    with TemporaryDirectory(prefix=".synthetic-", dir=OUTPUT_DIR) as temporary:
        staging = Path(temporary)
        (written, quantity, revenue, promoted, cancellations,
         negative) = write_master(staging / OUTPUT_NAMES[0], invoice_store,
                                   product_supplier, invoice_promotion)
        source_count = sum(n for (_, kind), n in sheet_counts.items() if kind == "source")
        removed = sum(n for (_, kind), n in sheet_counts.items() if kind == "overlap")
        checks = {
            "row_count_matches": written == source_count - removed,
            "quantity_matches": quantity == source_quantity,
            "revenue_matches": math.isclose(revenue, source_revenue, rel_tol=1e-12, abs_tol=1e-6),
            "cancellations_preserved": cancellations == source_cancellations,
            "negative_quantities_preserved": negative == source_negative,
            "store_keys_valid": set(invoice_store.values()) <= set(stores["StoreID"]),
            "supplier_keys_valid": set(product_supplier.values()) <= set(suppliers["SupplierID"]),
            "promotion_keys_valid": set(promotions["StoreID"]) <= set(stores["StoreID"]),
            "product_mapping_complete": len(product_map) == len(products),
        }
        if not all(checks.values()):
            raise ValueError(f"Validation failed: {checks}")

        for name, frame in zip(OUTPUT_NAMES[1:5], [stores, suppliers, product_map, promotions]):
            frame.to_csv(staging / name, index=False, encoding="utf-8")
        audit = [
            ("seed", SEED), ("store_count", STORE_COUNT), ("supplier_count", SUPPLIER_COUNT),
            ("promotion_cycle_days", PROMOTION_CYCLE_DAYS),
            ("promotion_length_days", PROMOTION_LENGTH_DAYS),
            ("source_rows", source_count), ("cross_sheet_overlap_removed", removed),
            ("output_rows", written), ("synthetic_transactions", 0),
            ("promoted_rows", promoted), ("quantity_total", quantity), ("revenue_total", revenue),
            ("cancellation_rows", cancellations), ("negative_quantity_rows", negative),
            ("promotion_count", len(promotions)),
        ]
        for (sheet, kind), count in sorted(sheet_counts.items()):
            audit.append((f"sheet:{sheet}:{kind}_rows", count))
        audit.extend((f"check:{name}", passed) for name, passed in checks.items())
        pd.DataFrame(audit, columns=["Metric", "Value"]).to_csv(
            staging / OUTPUT_NAMES[5], index=False, encoding="utf-8")
        for name in OUTPUT_NAMES:
            (staging / name).replace(OUTPUT_DIR / name)
    print(f"Generated {written:,} original lines. Cross-sheet overlaps removed: {removed:,}.")


if __name__ == "__main__":
    main()
