"""Create a separate, reproducible simulated demand layer and category map."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data" / "processed"
SEED = 42
CHUNK_SIZE = 50_000
SIMULATION_SHARE = 0.15

# First matching rule wins. Descriptions remain unchanged in the source data.
CATEGORY_RULES = {
    "Lighting": ("LIGHT", "LAMP", "CANDLE", "LANTERN"),
    "Kitchen and dining": ("MUG", "CUP", "PLATE", "BOWL", "TEAPOT", "SPOON", "CUTLERY", "COASTER", "KITCHEN"),
    "Home textiles": ("CUSHION", "PILLOW", "TOWEL", "BLANKET", "CURTAIN", "APRON", "TABLECLOTH"),
    "Decor": ("VASE", "FRAME", "MIRROR", "ORNAMENT", "STATUE", "WALL ART", "DECORATION"),
    "Storage": ("BASKET", "STORAGE", "BOX", "CONTAINER", "TIN", "SHELF"),
    "Gifts and stationery": ("CARD", "WRAP", "GIFT", "NOTEBOOK", "PENCIL", "STICKER", "BAG", "PAPER"),
    "Toys and games": ("TOY", "DOLL", "GAME", "PUZZLE", "TEDDY"),
    "Accessories": ("NECKLACE", "BRACELET", "EARRING", "SCARF", "PURSE", "UMBRELLA"),
}


def classify(description):
    """Assign a broad inferred category using description keywords."""
    words = str(description).upper()
    for category, keywords in CATEGORY_RULES.items():
        if any(keyword in words for keyword in keywords):
            return category
    return "Other"


def read_master(columns):
    return pd.read_csv(DATA_DIR / "synthetic_retail.csv", usecols=columns,
                       dtype={"StockCode": "string", "InvoiceNo": "string"},
                       chunksize=CHUNK_SIZE)


def iter_forecasting_transactions():
    """Yield a labeled combined view without copying or rewriting source files."""
    mapping = pd.read_csv(DATA_DIR / "product_category_map.csv", dtype={"StockCode": "string"})
    categories = mapping.set_index("StockCode")["ProductCategory"]
    if not categories.index.is_unique:
        raise ValueError("Product category mapping contains duplicate StockCodes.")
    columns = ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "Revenue",
               "TransactionRowID", "StoreID", "RecordOrigin", "IsSyntheticTransaction"]
    for chunk in read_master(columns):
        chunk["ProductCategory"] = chunk["StockCode"].map(categories).fillna("Other")
        yield chunk
    for chunk in pd.read_csv(DATA_DIR / "synthetic_store_demand.csv", usecols=columns + ["ProductCategory"],
                             dtype={"StockCode": "string", "InvoiceNo": "string"}, chunksize=CHUNK_SIZE):
        yield chunk


def build_category_map():
    """Use the most frequent description per product, with stable tie breaking."""
    descriptions = defaultdict(Counter)
    for chunk in read_master(["StockCode", "Description"]):
        counts = chunk.dropna().value_counts()
        for (product, description), count in counts.items():
            descriptions[product][description] += int(count)
        for product in chunk["StockCode"].dropna().unique():
            descriptions.setdefault(product, Counter())
    rows = []
    for product, counts in sorted(descriptions.items()):
        description = min(counts, key=lambda value: (-counts[value], value)) if counts else ""
        rows.append((product, classify(description)))
    return pd.DataFrame(rows, columns=["StockCode", "ProductCategory"])


def historical_patterns(category_map):
    """Estimate category weekday line counts and product-level sampling weights."""
    categories = category_map.set_index("StockCode")["ProductCategory"].to_dict()
    daily_counts = Counter()
    product_stats = defaultdict(lambda: [0, 0, 0.0])
    first_day, last_day = None, None
    columns = ["StockCode", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"]
    for chunk in read_master(columns):
        chunk["day"] = pd.to_datetime(chunk["InvoiceDate"]).dt.normalize()
        first_day = chunk["day"].min() if first_day is None else min(first_day, chunk["day"].min())
        last_day = chunk["day"].max() if last_day is None else max(last_day, chunk["day"].max())
        # Returns, cancellations and nonpositive prices do not generate new sales.
        sales = chunk.loc[(chunk["Quantity"] > 0) & (chunk["UnitPrice"] > 0)
                          & ~chunk["InvoiceNo"].str.startswith("C", na=False)].copy()
        sales["category"] = sales["StockCode"].map(categories)
        for (day, category), count in sales.groupby(["day", "category"]).size().items():
            daily_counts[(day, category)] += int(count)
        stats = sales.groupby("StockCode").agg(
            lines=("Quantity", "size"), units=("Quantity", "sum"), price=("UnitPrice", "sum"))
        for product, row in stats.iterrows():
            values = product_stats[product]
            values[0] += int(row["lines"])
            values[1] += int(row["units"])
            values[2] += float(row["price"])
    days = pd.date_range(first_day, last_day)
    products = defaultdict(list)
    for product, (lines, units, price) in sorted(product_stats.items()):
        products[categories[product]].append((product, lines, units / lines, price / lines))
    rates = {}
    for category in products:
        for weekday in range(7):
            values = [daily_counts[(day, category)] for day in days if day.dayofweek == weekday]
            rates[(category, weekday)] = sum(values) / len(values)
    return days, products, rates


def write_simulation(path, days, products, rates):
    """Draw independent new sales lines under fixed fictional store profiles."""
    rng = np.random.default_rng(SEED)
    categories = sorted(products)
    rows = []
    written = 0
    columns = ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "Revenue",
               "TransactionRowID", "StoreID", "ProductCategory", "RecordOrigin", "IsSyntheticTransaction"]
    pools = {}
    for category in categories:
        pool = products[category]
        weights = np.array([item[1] for item in pool], dtype=float)
        pools[category] = (pool, weights / weights.sum())

    def flush():
        nonlocal written
        if rows:
            pd.DataFrame(rows, columns=columns).to_csv(
                path, mode="w" if written == 0 else "a", header=written == 0, index=False)
            written += len(rows)
            rows.clear()

    for day in days:
        for store in range(12):
            level = 0.6 + (store % 6) * 0.16
            weekday_factor = 1.35 if day.dayofweek == store % 7 else 0.95
            for index, category in enumerate(categories):
                preference = 1.6 if index % 4 == store % 4 else 0.85
                rate = rates[(category, day.dayofweek)] * SIMULATION_SHARE / 12
                count = rng.poisson(rate * level * weekday_factor * preference)
                pool, weights = pools[category]
                for choice in rng.choice(len(pool), size=count, p=weights):
                    product, _, mean_units, price = pool[choice]
                    quantity = max(1, int(rng.poisson(mean_units)))
                    row_id = f"SIM:{written + len(rows) + 1:09}"
                    rows.append((row_id, product, day, quantity, round(price, 2),
                                 round(quantity * round(price, 2), 2), row_id, f"ST{store + 1:03}",
                                 category, "synthetic", True))
            if len(rows) >= CHUNK_SIZE:
                flush()
    flush()
    if written == 0:
        raise ValueError("No simulated transactions were generated.")
    return written


def main():
    outputs = [DATA_DIR / "product_category_map.csv", DATA_DIR / "synthetic_store_demand.csv"]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Output already exists. Move it before generating a new version.")
    category_map = build_category_map()
    days, products, rates = historical_patterns(category_map)
    with TemporaryDirectory(prefix=".store-demand-", dir=DATA_DIR) as temporary:
        staging = Path(temporary)
        category_map.to_csv(staging / outputs[0].name, index=False)
        count = write_simulation(staging / outputs[1].name, days, products, rates)
        for output in outputs:
            (staging / output.name).replace(output)
    print(f"Wrote {len(category_map):,} product mappings and {count:,} simulated lines.")


if __name__ == "__main__":
    main()
