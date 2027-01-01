"""Compare the Kalshi data directory with the R2 per-file manifest."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, KALSHI_MARKETS, KALSHI_TRADES


def kalshi_inputs():
    return sorted([*KALSHI_MARKETS.glob("*.parquet"), *KALSHI_TRADES.glob("*.parquet")])


def input_identity(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def main():
    with (ROOT / "kalshi_input_manifest.csv").open(newline="", encoding="utf-8") as stream:
        expected = {r["path"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(stream)}
    paths = {p.relative_to(DATA_DIR).as_posix(): p for p in kalshi_inputs()}
    missing = sorted(expected.keys() - paths.keys())
    extra = sorted(paths.keys() - expected.keys())
    if missing or extra:
        sys.exit(f"Kalshi input list differs. Missing {len(missing)} files and found "
                 f"{len(extra)} extras. Examples: {missing[:3]}, {extra[:3]}")
    for relative, path in paths.items():
        if input_identity(path) != expected[relative]:
            sys.exit(f"Kalshi input differs from the manifest: {relative}")
    print(f"Verified {len(expected):,} Kalshi Parquet files.")


if __name__ == "__main__":
    main()
