"""Rebuild the exact Kalshi horizon medians and price-based fee example."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
import sys

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classify import get_group
from src.config import BIN_LABELS, DOMAINS, KALSHI_MARKETS, OUTPUT_DIR, SIZE_LABELS
from src.pipeline import kalshi_eligible_trades_sql


def summarize(connection):
    connection.create_function("kalshi_domain", get_group, ["VARCHAR"], "VARCHAR")
    size_counts = [f"count(*) FILTER (WHERE tbin = {idx})" for idx in range(len(BIN_LABELS))]
    domain_values = ", ".join(repr(domain) for domain in DOMAINS)
    market_glob = (KALSHI_MARKETS / "*.parquet").as_posix()
    return connection.execute(f"""
        WITH prefixes AS MATERIALIZED (
            SELECT cat_prefix, kalshi_domain(cat_prefix) AS domain
            FROM (
                SELECT DISTINCT regexp_extract(event_ticker, '^([A-Z0-9]+)', 1) AS cat_prefix
                FROM read_parquet(?)
            )
        )
        SELECT domain, sbin, count(*), median(hours_to_close),
               sum(7 * (yes_price / 100.0) * (1 - yes_price / 100.0)),
               histogram(trade_count), sum(trade_count),
               count(*) FILTER (WHERE trade_count > 10000),
               coalesce(sum(trade_count) FILTER (WHERE trade_count > 10000), 0),
               {", ".join(size_counts)}
        FROM ({kalshi_eligible_trades_sql()}) AS eligible JOIN prefixes USING (cat_prefix)
        WHERE domain IN ({domain_values})
        GROUP BY domain, sbin
    """, [market_glob]).fetchall()


def median_size(size_frequencies):
    """Recover the unweighted sample median from integer execution counts."""
    size = sum(size_frequencies.values())
    targets = ((size + 1) // 2, size // 2 + 1)
    selected = []
    cumulative = 0
    for quantity, frequency in sorted(size_frequencies.items()):
        cumulative += frequency
        while len(selected) < 2 and cumulative >= targets[len(selected)]:
            selected.append(quantity)
        if len(selected) == 2:
            return (selected[0] + selected[1]) / 2
    raise ValueError("Cannot calculate an execution-size median for an empty sample.")


def main():
    sample_grid = OUTPUT_DIR / "kalshi" / "calibration_matrix.csv"
    with sample_grid.open(newline="", encoding="utf-8") as stream:
        expected_counts = {(r["domain"], r["size_bin"], r["time_bin"]): int(r["n_trades"])
                           for r in csv.DictReader(stream)}
    destination = OUTPUT_DIR / "followup"
    destination.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={"threads": 4, "memory_limit": "8GB",
                                "temp_directory": str(destination / "duckdb-tmp")}) as connection:
        cells = summarize(connection)
    counts = {}
    medians = {}
    fees = {}
    frequencies = Counter()
    total_quantity = 0
    large_count = 0
    large_quantity = 0
    for domain, size, total, median, fee_sum, hist, quantity, n_large, qty_large, *horizon_counts in cells:
        label = SIZE_LABELS[size]
        medians[domain, label] = median
        fees[domain, label] = (total, fee_sum)
        frequencies.update(hist)
        total_quantity += quantity
        large_count += n_large
        large_quantity += qty_large
        for horizon, count in zip(BIN_LABELS, horizon_counts):
            counts[domain, label, horizon] = count
    if counts != expected_counts:
        raise ValueError(f"Execution counts do not match {sample_grid}. Check the input snapshot.")
    n_trades = sum(counts.values())
    if sum(frequencies.values()) != n_trades:
        raise ValueError("The size summary and descriptive execution counts disagree.")
    with (destination / "kalshi_execution_size_overall.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["n_trades", "median_quantity", "n_quantity_gt_10000",
                         "trade_share_gt_10000", "contract_share_gt_10000"])
        writer.writerow([n_trades, median_size(frequencies), large_count,
                         large_count / n_trades, large_quantity / total_quantity])
    with (destination / "kalshi_horizon_medians.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["domain", *[size.lower() + "_hours" for size in SIZE_LABELS]])
        for domain in DOMAINS:
            writer.writerow([domain, *(f"{medians[domain, size]:.6f}" for size in SIZE_LABELS)])
    with (destination / "kalshi_fee_proxy.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["domain", "n_trades", "mean_unrounded_proxy_cents"])
        for domain in ("Politics", "Sports"):
            n_trades = sum(fees[domain, size][0] for size in SIZE_LABELS)
            fee_sum = sum(fees[domain, size][1] for size in SIZE_LABELS)
            writer.writerow([domain, n_trades, f"{fee_sum / n_trades:.8f}"])
    print(f"Matched {len(counts)} descriptive calibration cells and {sum(counts.values()):,} executions.")


if __name__ == "__main__":
    main()
