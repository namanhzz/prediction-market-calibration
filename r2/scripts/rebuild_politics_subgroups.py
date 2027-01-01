"""Regenerate the political subgroup slope panel and the 1–3 hour composition check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classify import get_hierarchy
from src.config import BIN_LABELS, CELL_MIN, OUTPUT_DIR
from src.pipeline import fit_slopes_by_domain_time, kalshi_eligible_trades_sql


def load_trades(connection):
    """Use the same eligibility, price, horizon and quantity weights as the pooled fits."""
    histogram = connection.execute(f"""
        WITH eligible AS ({kalshi_eligible_trades_sql()})
        SELECT cat_prefix, tbin, yes_price, is_yes,
               SUM(trade_count) AS total_contracts, COUNT(*) AS n_trades
        FROM eligible
        GROUP BY ALL
    """).df()
    mapping = {
        series: category
        for series in histogram.cat_prefix.unique()
        for group, category, _ in [get_hierarchy(series)]
        if group == "Politics"
    }
    histogram["subcategory"] = histogram.cat_prefix.map(mapping)
    return histogram.dropna(subset=["subcategory"]).copy()


def build_panel(trades):
    """Fit each horizon with at least 200 executions and both outcomes represented."""
    panel = fit_slopes_by_domain_time(trades.assign(domain=trades.subcategory))
    return panel.rename(columns={"domain": "subcategory"}).sort_values(
        ["subcategory", "time_bin_order"], ignore_index=True
    )


def build_composition(trades, panel):
    """Report every observed subgroup, with the pooled fit also run after each omission."""
    short_trades = trades.loc[trades.tbin.eq(1)].copy()
    pooled = fit_slopes_by_domain_time(short_trades.assign(domain="Politics")).iloc[0]
    counts = short_trades.groupby("subcategory").n_trades.sum().sort_values(ascending=False)
    short_panel = panel.loc[panel.time_bin.eq(BIN_LABELS[1])].set_index("subcategory")
    rows = []
    for subgroup, count in counts.items():
        retained = short_trades.loc[short_trades.subcategory.ne(subgroup)]
        refit = fit_slopes_by_domain_time(retained.assign(domain="Politics"))
        rows.append({
            "subcategory": subgroup,
            "n_trades": int(count),
            "pct_of_bin": 100 * count / pooled.n_trades,
            "slope": None if count < CELL_MIN or subgroup not in short_panel.index
                     else float(short_panel.loc[subgroup, "slope_b"]),
            "leave_one_out_slope": float(refit.slope_b.iloc[0]) if not refit.empty else None,
        })
    return pd.DataFrame(rows), float(pooled.slope_b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR.parent / "supplementary")
    args = parser.parse_args()
    with duckdb.connect(config={"threads": "4", "memory_limit": "4GB"}) as connection:
        trades = load_trades(connection)
    panel = build_panel(trades)
    composition, pooled_slope = build_composition(trades, panel)
    args.output.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.output / "appendix_d_subcategory_slopes.csv", index=False)
    composition.to_csv(args.output / "appendix_d_simpsons_paradox.csv", index=False)
    print(json.dumps({
        "politics_executions": int(trades.n_trades.sum()),
        "subgroups_with_fit": int(panel.subcategory.nunique()),
        "subgroup_horizon_fits": len(panel),
        "short_bin_executions": int(composition.n_trades.sum()),
        "short_bin_slope": pooled_slope,
        "minimum_executions_per_fit": CELL_MIN,
    }, indent=2))


if __name__ == "__main__":
    main()
