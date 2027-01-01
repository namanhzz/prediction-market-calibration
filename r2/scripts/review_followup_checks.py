"""Reproduce the additional snapshot, residual-scale, and Politics checks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration import fit_logistic, fit_slope
from src.classify import classify_polymarket_domain, get_group
from src.config import (
    BIN_LABELS, CROSS_PLATFORM_DOMAINS, DATE_CUTOFF, KALSHI_MARKETS, KALSHI_TRADES,
    OUTPUT_DIR, PM_MARKETS, PM_TRADES, TRADE_CUTOFF,
)
from src.pipeline import size_bin_sql, time_bin_sql
from src.plotting import fig_hero_decomposition
from compare_politics_size_clusters import FIRST_HORIZON, LAST_HORIZON, cluster_bootstrap

OUT = OUTPUT_DIR / "followup"
ELECTION_WINDOW_START = "2024-11-04T00:00:00Z"
ELECTION_WINDOW_END = "2024-11-13T00:00:00Z"


def residual_and_snapshot_checks():
    keys = ["domain", "time_bin_order", "size_bin_order"]
    descriptive = pd.read_csv(OUTPUT_DIR / "kalshi/calibration_matrix_decomposed.csv")
    clustered = pd.read_csv(OUTPUT_DIR / "revision/cell_clustered_se.csv")
    grid = descriptive.merge(clustered, on=keys, validate="one_to_one", suffixes=("_descriptive", "_clustered"))
    assert len(grid) == 216
    design = np.hstack([pd.get_dummies(list(zip(grid.domain, grid[key])), dtype=float).to_numpy()
                        for key in keys[1:]])
    projection = design @ np.linalg.pinv(design)
    residual = np.eye(len(grid)) - projection
    se2 = grid.event_clustered_se.to_numpy() ** 2
    extra = pd.get_dummies(list(zip(grid.time_bin_order, grid.size_bin_order)), dtype=float).to_numpy()
    extended = np.column_stack([design, extra])
    descriptive_slopes = grid.slope_b_descriptive
    clustered_residuals = residual @ grid.slope_b_clustered
    total_ss = float(np.sum((descriptive_slopes - descriptive_slopes.mean()) ** 2))
    descriptive_rss = float(np.sum((residual @ descriptive_slopes) ** 2))
    extended_rss = float(np.sum((descriptive_slopes - extended @ np.linalg.lstsq(extended, descriptive_slopes, rcond=None)[0]) ** 2))
    absolute_changes = (descriptive_slopes - grid.slope_b_clustered).abs()
    metrics = dict(
        cells=len(grid), design_rank=np.linalg.matrix_rank(design),
        descriptive_executions=int(grid.n_trades_descriptive.sum()),
        clustered_refit_executions=int(grid.n_trades_clustered.sum()),
        mean_absolute_slope_change=absolute_changes.mean(),
        max_absolute_slope_change=absolute_changes.max(),
        leverage_min=projection.diagonal().min(), leverage_max=projection.diagonal().max(),
        event_se_min=grid.event_clustered_se.min(), event_se_median=grid.event_clustered_se.median(),
        event_se_max=grid.event_clustered_se.max(), event_clusters_min=grid.n_events.min(),
        event_clusters_max=grid.n_events.max(), sum_event_se_squared=se2.sum(),
        mean_event_se_squared=se2.mean(),
        minimum_expected_rss_independent=float(residual.diagonal() @ se2),
        observed_rss_descriptive=descriptive_rss,
        observed_rss_clustered_refit=float(np.sum(clustered_residuals ** 2)),
        standardized_residual_sd=float(np.std(clustered_residuals / np.sqrt(se2), ddof=1)),
        extra_horizon_by_size_df=np.linalg.matrix_rank(extended) - np.linalg.matrix_rank(design),
        extra_horizon_by_size_r2=(descriptive_rss - extended_rss) / total_ss,
    )
    pd.DataFrame([metrics]).to_csv(OUT / "slope_residual_diagnostic.csv", index=False)
    fig_hero_decomposition(descriptive, OUT / "figure4_r2_decomposition")

    # Earlier values transcribed from Table C.15 of the archived manuscript.
    earlier = [1.116, 0.936, 1.277, 1.234, 1.982, 1.681, 1.086]
    later = pd.read_csv(OUTPUT_DIR / "cross_platform/polymarket_slopes_by_domain_time.csv")
    later = later[(later.domain == "Politics") & (later.time_bin_order >= 3)].sort_values("time_bin_order")
    assert len(later) == len(earlier)
    aligned = later[["time_bin", "time_bin_order", "slope_b"]].rename(columns={"slope_b": "later"}).assign(earlier=earlier)
    aligned.to_csv(OUT / "polymarket_politics_snapshot_slopes.csv", index=False)
    print(pd.DataFrame([metrics]).to_string(index=False), flush=True)
    print(aligned[["earlier", "later"]].mean().to_dict(), flush=True)


def load_markets(conn, platform, include_finance=False):
    if platform == "Kalshi":
        path = (KALSHI_MARKETS / "*.parquet").as_posix()
        key = "regexp_extract(event_ticker, '^([A-Z0-9]+)', 1)"
        classifier = get_group
        domains = {"Politics", "Sports"}
    else:
        path = PM_MARKETS.as_posix()
        key = "title"
        classifier = classify_polymarket_domain
        domains = CROSS_PLATFORM_DOMAINS if include_finance else {"Politics", "Sports", "Crypto"}
    markets = conn.execute(f"""
        SELECT ticker, event_ticker, close_time, result, status, {key} AS category
        FROM read_parquet(?)
    """, [path]).df()
    markets["domain"] = markets.category.map(classifier)
    if platform == "Kalshi":
        past = markets[pd.to_datetime(markets.close_time, utc=True) <= pd.Timestamp(DATE_CUTOFF)].copy()
        past["has_final_outcome"] = past.status.eq("finalized") & past.result.isin(["yes", "no"])
        past.groupby(["domain", "has_final_outcome", "status"], dropna=False).size().rename("contracts").reset_index().to_csv(
            OUT / "kalshi_past_close_status.csv", index=False
        )
    return markets[markets.domain.isin(domains) & markets.status.eq("finalized") & markets.result.isin(["yes", "no"])][
        ["ticker", "event_ticker", "close_time", "result", "domain"]
    ]


def prepare_trade_counts(conn, platform):
    markets = load_markets(conn, platform)
    conn.register("eligible_markets", markets)
    trade_path = (KALSHI_TRADES / "*.parquet").as_posix() if platform == "Kalshi" else PM_TRADES.as_posix()
    conn.execute("""
        CREATE TEMP TABLE trade_counts AS
        SELECT t.ticker, count(*) AS n_eligible, count(*) FILTER (WHERE t.yes_price BETWEEN 5 AND 95) AS n_in_range
        FROM read_parquet(?) AS t JOIN eligible_markets AS m ON m.ticker = t.ticker
        WHERE t.created_time <= CAST(? AS TIMESTAMPTZ) AND t.created_time < m.close_time
        GROUP BY t.ticker HAVING count(*) >= 10
    """, [trade_path, TRADE_CUTOFF])
    return trade_path


def prepare_histograms(conn, platform):
    trade_path = prepare_trade_counts(conn, platform)
    conn.execute(f"""
        CREATE TEMP TABLE review_trade_hist AS
        WITH valid AS (
            SELECT m.domain, m.ticker, m.event_ticker, t.yes_price, t.count AS q,
                   (m.result = 'yes')::INTEGER AS is_yes, ({size_bin_sql()}) AS sbin,
                   (epoch_us(m.close_time) - epoch_us(t.created_time)) / 3600000000.0 AS hours_to_close,
                   (m.close_time >= TIMESTAMPTZ '{ELECTION_WINDOW_START}' AND m.close_time < TIMESTAMPTZ '{ELECTION_WINDOW_END}') AS in_window,
                   c.n_in_range >= 10 AS qualifies_after_price_filter
            FROM read_parquet(?) AS t
            JOIN eligible_markets AS m ON m.ticker = t.ticker
            JOIN trade_counts AS c ON c.ticker = t.ticker
            WHERE t.created_time <= CAST(? AS TIMESTAMPTZ) AND t.created_time < m.close_time AND t.yes_price BETWEEN 5 AND 95
        )
        SELECT domain, ticker, event_ticker, yes_price, is_yes, sbin, ({time_bin_sql()}) AS tbin,
               in_window, qualifies_after_price_filter, sum(q)::DOUBLE AS quantity, count(*) AS n_trades
        FROM valid GROUP BY ALL
    """, [trade_path, TRADE_CUTOFF])


def politics_calibration_sizes(conn, platform):
    """Summarize sizes in the same Politics execution sample as the main fits."""
    trade_path = (KALSHI_TRADES / "*.parquet").as_posix() if platform == "Kalshi" else PM_TRADES.as_posix()
    total, median, large_share = conn.execute(f"""
        WITH candidates AS (
            SELECT t.count AS quantity, ({size_bin_sql()}) AS sbin,
                   (epoch_us(m.close_time) - epoch_us(t.created_time)) / 3600000000.0 AS hours_to_close
            FROM read_parquet(?) AS t
            JOIN eligible_markets AS m ON m.ticker = t.ticker
            JOIN trade_counts AS c ON c.ticker = t.ticker
            WHERE m.domain = 'Politics' AND t.created_time <= CAST(? AS TIMESTAMPTZ)
              AND t.created_time < m.close_time AND t.yes_price BETWEEN 5 AND 95
        )
        SELECT count(*), median(quantity), sum(quantity) FILTER (WHERE sbin = 3) / sum(quantity)
        FROM candidates WHERE sbin >= 0 AND ({time_bin_sql()}) >= 0
    """, [trade_path, TRADE_CUTOFF]).fetchone()
    return dict(platform=platform, domain="Politics", n_trades=total,
                median_size=round(float(median), 1), frac_vol_from_large=round(float(large_share), 4))


def pooled_checks(conn, platform):
    sample = conn.execute("""
        SELECT domain, sbin, yes_price, is_yes, sum(quantity) AS quantity
        FROM review_trade_hist WHERE qualifies_after_price_filter AND sbin IN (0, 3) GROUP BY ALL
    """).df()
    population = conn.execute("""
        SELECT domain, count(DISTINCT ticker) AS contracts, count(DISTINCT event_ticker) AS events
        FROM review_trade_hist WHERE qualifies_after_price_filter GROUP BY domain
    """).df().set_index("domain")
    archived_path = ("robustness/whale_effect_clustered_bootstrap.csv" if platform == "Kalshi"
                     else "cross_platform/polymarket_whale_clustered_bootstrap.csv")
    archived = pd.read_csv(OUTPUT_DIR / archived_path)
    points = []
    for domain, cell in sample.groupby("domain"):
        slopes = {}
        for size, prices in cell.groupby("sbin"):
            slopes[size] = fit_slope(prices.yes_price.to_numpy(float), prices.is_yes.to_numpy(float), prices.quantity.to_numpy(float))
        counts = population.loc[domain]
        group = archived[archived.domain.eq(domain)]
        assert len(group) > 0
        for row in group.itertuples(index=False):
            n_clusters = counts.events if row.method == "event_clustered" else counts.contracts
            if int(n_clusters) != int(row.n_clusters):
                raise ValueError(f"{platform} {domain} {row.method} does not match archived cluster counts")
        points.append(dict(platform=platform, domain=domain, observed_contrast=slopes[3]-slopes[0],
                           single_slope=slopes[0], large_slope=slopes[3], n_contracts=int(counts.contracts), n_event_ids=int(counts.events)))
    return points


def politics_checks(conn, platform):
    bins = conn.execute("""
        SELECT in_window, tbin, sbin, yes_price, is_yes, sum(quantity) AS quantity, sum(n_trades) AS n_trades
        FROM review_trade_hist WHERE domain = 'Politics' AND sbin >= 0 AND tbin >= 0 GROUP BY ALL
    """).df()
    group = "event_ticker" if platform == "Kalshi" else "ticker"
    weights = conn.execute(f"""
        SELECT {group} AS group_id, sum(quantity) AS volume, sum(quantity) FILTER (WHERE in_window) AS window_volume
        FROM review_trade_hist WHERE domain = 'Politics' AND sbin >= 0 AND tbin >= 0 GROUP BY {group}
    """).df().sort_values("volume", ascending=False)
    total = weights.volume.sum()
    volume = dict(platform=platform, group_unit="event" if platform == "Kalshi" else "contract", groups=len(weights),
                  top_share=weights.volume.iloc[0] / total, top_five_share=weights.volume.iloc[:5].sum() / total,
                  top_ten_share=weights.volume.iloc[:10].sum() / total, closing_window_share=weights.window_volume.sum() / total)

    source_path = ("kalshi/calibration_slopes_by_domain_time.csv" if platform == "Kalshi"
                   else "cross_platform/polymarket_slopes_by_domain_time.csv")
    source = pd.read_csv(OUTPUT_DIR / source_path).query("domain == 'Politics'").sort_values("time_bin_order")
    rows = []
    for window_flag in (False, True):
        current = bins[bins.in_window.eq(False)] if window_flag else bins
        collapsed = current.groupby(["tbin", "sbin", "yes_price", "is_yes"], as_index=False)[["quantity", "n_trades"]].sum()
        for horizon, cells in collapsed.groupby("tbin"):
            point = fit_logistic(cells.yes_price.to_numpy(float), cells.is_yes.to_numpy(float), cells.quantity.to_numpy(float))
            if point is None:
                raise ValueError(f"Missing pooled {platform} slope at {BIN_LABELS[horizon]}")
            if not window_flag and abs(point[0] - source.slope_b.iloc[horizon]) > .003:
                raise ValueError(f"{platform} Politics baseline slope drift at {BIN_LABELS[horizon]}: {point[0]} vs {source.slope_b.iloc[horizon]}")
            by_size = []
            for size in (0, 3):
                pieces = cells[cells.sbin.eq(size)]
                fit = fit_logistic(pieces.yes_price.to_numpy(float), pieces.is_yes.to_numpy(float), pieces.quantity.to_numpy(float))
                by_size.append(fit[0] if fit else np.nan)
            rows.append(dict(platform=platform, exclude_closing_window=window_flag, horizon=horizon,
                             time_bin=BIN_LABELS[horizon], n_trades=int(cells.n_trades.sum()),
                             pooled_slope=point[0], large_minus_single=by_size[1]-by_size[0]))
    return volume, rows


def polymarket_size_bins(conn):
    """Measure executions excluded by the size intervals and refit alternatives."""
    markets = load_markets(conn, "Polymarket", include_finance=True)
    conn.register("resolved_markets", markets)
    source = [PM_TRADES.as_posix(), TRADE_CUTOFF]
    conn.execute("""
        CREATE TEMP TABLE size_audit_markets AS
        WITH eligible AS (
            SELECT t.ticker, count(*) FILTER (WHERE t.yes_price BETWEEN 5 AND 95) >= 10 AS post_price
            FROM read_parquet(?) t JOIN resolved_markets m ON t.ticker = m.ticker
            WHERE t.created_time <= CAST(? AS TIMESTAMPTZ) AND t.created_time < m.close_time
            GROUP BY t.ticker HAVING count(*) >= 10
        )
        SELECT m.*, e.post_price FROM resolved_markets m JOIN eligible e ON m.ticker = e.ticker
    """, source)
    hist = conn.execute(f"""
        WITH eligible AS (
            SELECT m.domain, t.yes_price, (m.result = 'yes')::INTEGER AS is_yes, m.post_price,
                   ({size_bin_sql()}) AS primary_bin, t.count AS quantity,
                   (epoch_us(m.close_time) - epoch_us(t.created_time)) / 3600000000.0 AS hours_to_close,
                   CASE WHEN t.count = 1 THEN 0
                        WHEN t.count > 1 AND t.count <= 10 THEN 1
                        WHEN t.count > 10 AND t.count <= 100 THEN 2
                        WHEN t.count > 100 AND isfinite(t.count) THEN 3
                        ELSE -1 END AS gaps_closed,
                   isfinite(t.count) AND t.count > 0 AND t.count < 1 AS below_one
            FROM read_parquet(?) t JOIN size_audit_markets m ON t.ticker = m.ticker
            WHERE t.created_time <= CAST(? AS TIMESTAMPTZ) AND t.created_time < m.close_time
              AND t.yes_price BETWEEN 5 AND 95
        )
        SELECT domain, ({time_bin_sql()}) AS horizon, yes_price, is_yes, post_price,
               primary_bin, gaps_closed, below_one, count(*) AS executions, sum(quantity) AS quantity
        FROM eligible GROUP BY ALL
    """, source).df()
    hist = hist[hist.horizon.ge(0)]
    coverage = []
    for name, sample in [*hist.groupby("domain"), ("All", hist)]:
        excluded = sample[sample.primary_bin.lt(0)]
        coverage.append(dict(
            domain=name, eligible_executions=int(sample.executions.sum()),
            excluded_executions=int(excluded.executions.sum()),
            eligible_quantity=sample.quantity.sum(), excluded_quantity=excluded.quantity.sum(),
        ))
    coverage = pd.DataFrame(coverage)
    coverage["excluded_execution_share"] = coverage.excluded_executions / coverage.eligible_executions
    coverage["excluded_quantity_share"] = coverage.excluded_quantity / coverage.eligible_quantity
    coverage.to_csv(OUT / "polymarket_size_bin_coverage.csv", index=False)

    def slope(cell, estimator):
        grouped = cell.groupby(["yes_price", "is_yes"], as_index=False).quantity.sum()
        return estimator(grouped.yes_price.to_numpy(float), grouped.is_yes.to_numpy(float),
                         grouped.quantity.to_numpy(float))

    politics = hist[hist.domain.eq("Politics")]
    rows = []
    for name, sizes in (
        ("primary_intervals", politics.primary_bin),
        ("closed_gaps_exactly_one", politics.gaps_closed),
        ("all_positive_up_to_one", politics.gaps_closed.mask(politics.below_one, 0)),
    ):
        sample = politics.assign(size_bin=sizes)
        sample = sample[sample.size_bin.ge(0)]
        horizon_slopes = [
            slope(cell, fit_logistic)[0]
            for _, cell in sample[sample.horizon.between(FIRST_HORIZON, LAST_HORIZON)].groupby("horizon")
        ]
        assert len(horizon_slopes) == LAST_HORIZON - FIRST_HORIZON + 1
        pooled = sample[sample.post_price]
        single = slope(pooled[pooled.size_bin.eq(0)], fit_slope)
        large = slope(pooled[pooled.size_bin.eq(3)], fit_slope)
        rows.append(dict(size_rule=name, politics_seven_horizon_mean=np.mean(horizon_slopes),
                         pooled_single_slope=single, pooled_large_slope=large,
                         pooled_large_minus_single=large-single))
    pd.DataFrame(rows).to_csv(OUT / "polymarket_size_bin_sensitivity.csv", index=False)
    print(coverage.to_string(index=False), flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def clustered_burst_checks(connection):
    markets = load_markets(connection, "Kalshi")
    connection.register("politics", markets[markets.domain.eq("Politics")])
    trade_path = (KALSHI_TRADES / "*.parquet").as_posix()
    data = connection.execute(f"""
        WITH eligible AS (
            SELECT m.ticker, m.event_ticker, t.yes_price, t.count AS quantity,
                   t.created_time, coalesce(t.taker_side, '') AS taker_side,
                   (m.result = 'yes')::INTEGER AS outcome,
                   extract(epoch FROM (m.close_time - t.created_time)) / 3600.0 AS hours_to_close,
                   count(*) OVER (PARTITION BY t.ticker) AS eligible_count
            FROM read_parquet(?) AS t JOIN politics AS m ON m.ticker = t.ticker
            WHERE t.created_time <= CAST(? AS TIMESTAMPTZ) AND t.created_time < m.close_time
        ),
        priced AS (
            SELECT *, ({time_bin_sql()}) AS horizon
            FROM eligible WHERE eligible_count >= 10 AND yes_price BETWEEN 5 AND 95
        ),
        grouped AS (
            SELECT *,
                   sum(quantity) OVER (PARTITION BY ticker, created_time, taker_side, yes_price) AS same_price,
                   sum(quantity) OVER (PARTITION BY ticker, created_time, taker_side) AS across_prices
            FROM priced WHERE horizon BETWEEN {FIRST_HORIZON} AND {LAST_HORIZON}
        )
        SELECT grouping, ticker, event_ticker, horizon, yes_price, outcome,
               CASE WHEN group_quantity = 1 THEN 0 ELSE 3 END AS size_bin,
               sum(quantity) AS contracts
        FROM grouped, LATERAL (VALUES ('same_price', same_price), ('across_prices', across_prices))
             AS burst(grouping, group_quantity)
        WHERE group_quantity = 1 OR group_quantity > 100
        GROUP BY ALL
    """, [trade_path, TRADE_CUTOFF]).df()
    results = []
    for grouping, sample in data.groupby("grouping"):
        for cluster in ("ticker", "event_ticker"):
            seed = 2718 if cluster == "ticker" else 2719
            results.append(dict(grouping=grouping, cluster=cluster,
                                **cluster_bootstrap(sample, cluster, 5000, seed)))
    table = pd.DataFrame(results)
    table.to_csv(OUT / "kalshi_politics_burst_clustered.csv", index=False)
    print(table.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="Run the checks requiring the normalized transaction files.")
    parser.add_argument("--bursts", action="store_true", help="Run the raw Kalshi clustered burst sensitivity.")
    parser.add_argument("--size-bins", action="store_true", help="Run the Polymarket fractional-size checks.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    residual_and_snapshot_checks()
    if args.raw:
        point_estimates, sensitivity, concentrations, calibration_sizes = [], [], [], []
        for platform in ("Kalshi", "Polymarket"):
            print(f"Reading {platform} transaction files", flush=True)
            with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as connection:
                prepare_histograms(connection, platform)
                point_estimates.extend(pooled_checks(connection, platform))
                shares, rows = politics_checks(connection, platform)
                calibration_sizes.append(politics_calibration_sizes(connection, platform))
            concentrations.append(shares)
            sensitivity.extend(rows)
        pd.DataFrame(point_estimates).to_csv(OUT / "pooled_observed_size_contrasts.csv", index=False)
        pd.DataFrame(concentrations).to_csv(OUT / "politics_concentration.csv", index=False)
        data = pd.DataFrame(sensitivity)
        data.to_csv(OUT / "politics_closing_window_by_horizon.csv", index=False)
        pd.DataFrame(calibration_sizes).to_csv(OUT / "politics_calibration_sizes.csv", index=False)
        print(pd.DataFrame(point_estimates).to_string(index=False), flush=True)
        print(pd.DataFrame(concentrations).to_string(index=False), flush=True)
        print(data[data.horizon.ge(2)].groupby(["platform", "exclude_closing_window"])[["pooled_slope", "large_minus_single"]].mean(), flush=True)
    if args.bursts:
        with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as connection:
            clustered_burst_checks(connection)
    if args.size_bins:
        with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as connection:
            polymarket_size_bins(connection)


if __name__ == "__main__":
    main()
