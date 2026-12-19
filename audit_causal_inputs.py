"""Verify fold provenance and protect existing outputs during causal backtesting."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from features import PROJECT_DIR
from pipeline_checks import file_hash, source_hashes
from prepare_fold_data import FOLD_DIR, prepare_fold


AUDIT = PROJECT_DIR / "outputs" / "causal_input_audit.json"
CUTOFFS = [("2011-09-10", "2011-10-10"), ("2011-10-10", "2011-11-09"),
           ("2011-11-09", "2011-12-09")]


def protected_hashes():
    hashes = source_hashes()
    paths = [PROJECT_DIR / "models"]
    paths += [PROJECT_DIR / "outputs" / name for name in ("backtesting", "forecasts", "diagnostics", "testing")]
    for directory in paths:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                hashes[str(path.relative_to(PROJECT_DIR))] = file_hash(path)
    for path in sorted(FOLD_DIR.rglob("*")):
        if path.is_file():
            hashes[str(path.relative_to(PROJECT_DIR))] = file_hash(path)
    return hashes


def audit_inputs():
    if AUDIT.exists():
        raise FileExistsError("An audit already exists. Preserve it or choose a new audit path.")
    fold_checks = []
    with TemporaryDirectory(prefix=".causal-audit-", dir=PROJECT_DIR) as temporary:
        for cutoff, end in CUTOFFS:
            regenerated = prepare_fold(cutoff, end, Path(temporary))
            existing = FOLD_DIR / cutoff
            for name in ("manifest.json", "product_category_map.csv", "synthetic_store_demand.csv"):
                if file_hash(regenerated / name) != file_hash(existing / name):
                    raise ValueError(f"Fold {cutoff} differs when regenerated: {name}")
            fold_checks.append({"Cutoff": cutoff, "ValidationEnd": end, "Regeneration": "identical"})
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps({"FoldChecks": fold_checks, "ProtectedHashes": protected_hashes()}, indent=2),
                     encoding="utf-8")


def verify_after():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if protected_hashes() != audit["ProtectedHashes"]:
        raise ValueError("An existing source, model, forecast, report or fold artifact changed.")
    destination = PROJECT_DIR / "outputs" / "causal_backtesting" / "integrity_check.json"
    destination.write_text(json.dumps({"ProtectedFilesUnchanged": True, "FoldChecks": audit["FoldChecks"]},
                                      indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-after", action="store_true")
    args = parser.parse_args()
    verify_after() if args.verify_after else audit_inputs()
