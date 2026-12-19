"""Prepare isolated, cutoff-specific categories and simulated demand for backtests."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from generate_store_demand import SEED, classify, write_simulation
from features import FEATURE_DIR, PROCESSED_DIR, SERIES_KEYS


FOLD_DIR = PROCESSED_DIR / "folds"
MASTER = PROCESSED_DIR / "synthetic_retail.csv"
CHUNK_SIZE = 50_000


def historical_chunks(source, columns, cutoff):
    """Filter dates before fitting any mapping or simulation statistics."""
    cutoff = pd.Timestamp(cutoff).normalize()
    for chunk in pd.read_csv(source, usecols=list(set(columns + ["InvoiceDate"])),
                             dtype={"StockCode": "string", "InvoiceNo": "string"},
                             chunksize=CHUNK_SIZE):
        chunk["InvoiceDate"] = pd.to_datetime(chunk["InvoiceDate"], errors="raise")
        yield chunk.loc[chunk["InvoiceDate"] < cutoff + pd.Timedelta(days=1)].copy()


def fit_category_map(source, cutoff):
    """Infer each product category using descriptions observed by cutoff."""
    descriptions = defaultdict(Counter)
    for chunk in historical_chunks(source, ["StockCode", "Description"], cutoff):
        counts = chunk[["StockCode", "Description"]].dropna().value_counts()
        for (product, description), count in counts.items():
            descriptions[product][description] += int(count)
        for product in chunk["StockCode"].dropna().unique():
            descriptions.setdefault(product, Counter())
    rows = []
    for product, counts in sorted(descriptions.items()):
        description = min(counts, key=lambda value: (-counts[value], value)) if counts else ""
        rows.append((product, classify(description)))
    if not rows:
        raise ValueError("No historical products at the cutoff.")
    return pd.DataFrame(rows, columns=["StockCode", "ProductCategory"])


def fit_simulation(source, cutoff, mapping):
    """Estimate weekday rates and product weights from historical sales only."""
    cutoff = pd.Timestamp(cutoff).normalize()
    categories = mapping.set_index("StockCode")["ProductCategory"].to_dict()
    daily_counts = Counter()
    product_stats = defaultdict(lambda: [0, 0, 0.0])
    first_day = None
    columns = ["StockCode", "InvoiceNo", "Quantity", "UnitPrice"]
    for chunk in historical_chunks(source, columns, cutoff):
        if chunk.empty:
            continue
        chunk["day"] = chunk["InvoiceDate"].dt.normalize()
        day = chunk["day"].min()
        first_day = day if first_day is None else min(first_day, day)
        sales = chunk.loc[(chunk["Quantity"] > 0) & (chunk["UnitPrice"] > 0)
                          & ~chunk["InvoiceNo"].str.startswith("C", na=False)].copy()
        sales["category"] = sales["StockCode"].map(categories)
        for key, count in sales.groupby(["day", "category"]).size().items():
            daily_counts[key] += int(count)
        stats = sales.groupby("StockCode").agg(
            lines=("Quantity", "size"), units=("Quantity", "sum"), price=("UnitPrice", "sum"))
        for product, row in stats.iterrows():
            values = product_stats[product]
            values[0] += int(row["lines"])
            values[1] += int(row["units"])
            values[2] += float(row["price"])
    if first_day is None or not product_stats:
        raise ValueError("No eligible historical sales at the cutoff.")
    days = pd.date_range(first_day, cutoff)
    products = defaultdict(list)
    for product, (lines, units, price) in sorted(product_stats.items()):
        products[categories[product]].append((product, lines, units / lines, price / lines))
    rates = {}
    for category in products:
        for weekday in range(7):
            counts = [daily_counts[(day, category)] for day in days if day.dayofweek == weekday]
            rates[(category, weekday)] = sum(counts) / len(counts) if counts else 0.0
    return first_day, products, rates


def prepare_fold(cutoff, validation_end, output_root=FOLD_DIR, source=MASTER):
    """Write a new fold directory without changing existing source or model files."""
    cutoff = pd.Timestamp(cutoff).normalize()
    validation_end = pd.Timestamp(validation_end).normalize()
    if validation_end <= cutoff:
        raise ValueError("Validation must end after the training cutoff.")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / str(cutoff.date())
    if destination.exists():
        raise FileExistsError(f"Fold directory already exists: {destination}")
    mapping = fit_category_map(source, cutoff)
    first_day, products, rates = fit_simulation(source, cutoff, mapping)
    # Generation advances forward from fixed training-only rates, including validation days.
    days = pd.date_range(first_day, validation_end)
    with TemporaryDirectory(prefix=".fold-", dir=output_root) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        mapping.to_csv(staging / "product_category_map.csv", index=False)
        count = write_simulation(staging / "synthetic_store_demand.csv", days, products, rates)
        manifest = {"TrainingCutoff": str(cutoff.date()), "ValidationEnd": str(validation_end.date()),
                    "FirstDate": str(first_day.date()), "Seed": SEED, "SyntheticRows": count,
                    "MappedProducts": len(mapping), "UnknownProductCategory": "Other",
                    "FitSource": "original_master_rows_through_cutoff",
                    "SyntheticIDs": "unique within this fold"}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.replace(destination)
    return destination


def iter_fold_transactions(directory, source=MASTER):
    """Yield original rows with frozen categories and this fold's simulated rows."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    mapping = pd.read_csv(directory / "product_category_map.csv", dtype={"StockCode": "string"})
    categories = mapping.set_index("StockCode")["ProductCategory"]
    columns = ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "Revenue",
               "TransactionRowID", "StoreID", "RecordOrigin", "IsSyntheticTransaction"]
    for chunk in historical_chunks(source, columns, manifest["ValidationEnd"]):
        chunk["ProductCategory"] = chunk["StockCode"].map(categories).fillna("Other")
        yield chunk
    yield from pd.read_csv(directory / "synthetic_store_demand.csv", usecols=columns + ["ProductCategory"],
                           dtype={"StockCode": "string", "InvoiceNo": "string"}, chunksize=CHUNK_SIZE)


class FoldDailySource:
    """Read original daily demand with frozen categories and fold-specific simulation."""

    def __init__(self, directory, feature_path=FEATURE_DIR / "forecasting_features.csv"):
        self.directory = Path(directory)
        self.feature_path = Path(feature_path)
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        self.categories = pd.read_csv(self.directory / "product_category_map.csv",
                                      dtype={"StockCode": "string"}).set_index("StockCode")["ProductCategory"]

    @staticmethod
    def selected(identity, percent):
        if percent == 100:
            return True
        digest = hashlib.sha256("|".join(str(identity[key]) for key in SERIES_KEYS).encode()).digest()
        return int.from_bytes(digest[:8], "big") % 10_000 < round(percent * 100)

    def iter_series(self, first_day, last_day, series_percent=100, include_keys=False):
        from train_models import iter_daily_series

        first_day, last_day = pd.Timestamp(first_day), pd.Timestamp(last_day)
        if not 0 < series_percent <= 100 or last_day > pd.Timestamp(self.manifest["ValidationEnd"]):
            raise ValueError("Invalid fold date range or series percentage.")
        columns = ["Date", "DailyDemand"] + (SERIES_KEYS if include_keys else ["RecordOrigin"])
        # Discard the old simulated series and replace the old category with the frozen map.
        for series in iter_daily_series(self.feature_path, first_day, last_day, include_keys=True):
            if series["RecordOrigin"].iloc[0] != "original":
                continue
            series = series.copy()
            product = series["StockCode"].iloc[0]
            series["ProductCategory"] = self.categories.get(product, "Other")
            identity = {key: series[key].iloc[0] for key in SERIES_KEYS}
            if self.selected(identity, series_percent):
                yield series[columns]

        synthetic = pd.read_csv(self.directory / "synthetic_store_demand.csv",
                                usecols=["InvoiceDate", "StoreID", "StockCode", "ProductCategory", "Quantity"],
                                dtype={"StockCode": "string", "StoreID": "string"})
        synthetic["Date"] = pd.to_datetime(synthetic["InvoiceDate"]).dt.normalize()
        synthetic = synthetic.loc[synthetic["Date"] <= last_day]
        keys = ["StoreID", "StockCode", "ProductCategory"]
        daily = synthetic.groupby(keys + ["Date"], observed=True, as_index=False)["Quantity"].sum()
        for key, sales in daily.groupby(keys, observed=True, sort=False):
            identity = dict(zip(keys, key))
            identity.update(RecordOrigin="synthetic", IsSyntheticTransaction=True)
            start = max(first_day, sales["Date"].min())
            if start > last_day or not self.selected(identity, series_percent):
                continue
            dates = pd.date_range(start, last_day)
            demand = sales.set_index("Date")["Quantity"].reindex(dates, fill_value=0)
            frame = pd.DataFrame({"Date": dates, "DailyDemand": demand.to_numpy(dtype="float32")})
            for name in SERIES_KEYS:
                frame[name] = identity[name]
            yield frame[columns]


def main():
    parser = argparse.ArgumentParser(description="Prepare cutoff-specific fold data.")
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--validation-end", required=True)
    parser.add_argument("--output-root", type=Path, default=FOLD_DIR)
    args = parser.parse_args()
    print(prepare_fold(args.cutoff, args.validation_end, args.output_root))


if __name__ == "__main__":
    main()
