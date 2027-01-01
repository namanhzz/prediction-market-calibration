"""Bootstrap the same within-horizon Politics size contrast on both exchanges."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration import fit_logistic
from src.classify import classify_polymarket_domain, get_group
from src.config import C_REG, TRADE_CUTOFF, KALSHI_MARKETS, KALSHI_TRADES, OUTPUT_DIR, PM_MARKETS, PM_TRADES
from src.pipeline import size_bin_sql, time_bin_sql

PRICES = np.arange(5, 96)
LOG_ODDS = logit(PRICES / 100)
FIRST_HORIZON = 2
LAST_HORIZON = 8
HORIZONS = tuple(range(FIRST_HORIZON, LAST_HORIZON + 1))


def political_trade_histograms(conn, platform):
    if platform == "Kalshi":
        market_path = (KALSHI_MARKETS / "*.parquet").as_posix()
        trade_path = (KALSHI_TRADES / "*.parquet").as_posix()
        domain_source = "regexp_extract(event_ticker, '^([A-Z0-9]+)', 1)"
        classifier = get_group
    else:
        market_path = PM_MARKETS.as_posix()
        trade_path = PM_TRADES.as_posix()
        domain_source = "title"
        classifier = classify_polymarket_domain

    markets = conn.execute(f"""
        SELECT ticker, event_ticker, result, close_time, {domain_source} AS domain_source
        FROM '{market_path}'
        WHERE status = 'finalized' AND result IN ('yes', 'no')
    """).df()
    domain_labels = markets["domain_source"].map(classifier)
    conn.register("politics", markets.loc[domain_labels.eq("Politics")])
    return conn.execute(f"""
        WITH eligible_trades AS (
            SELECT m.ticker, m.event_ticker, t.yes_price, t.count AS quantity,
                   CASE WHEN m.result = 'yes' THEN 1 ELSE 0 END AS outcome,
                   ({size_bin_sql()}) AS size_bin,
                   (epoch_us(m.close_time) - epoch_us(t.created_time)) / 3600000000.0 AS hours_to_close
            FROM '{trade_path}' AS t
            INNER JOIN politics AS m ON m.ticker = t.ticker
            WHERE t.created_time <= TIMESTAMPTZ '{TRADE_CUTOFF}'
              AND m.close_time > t.created_time
        ),
        market_counts AS (
            SELECT ticker FROM eligible_trades GROUP BY ticker HAVING COUNT(*) >= 10
        ),
        filtered AS (
            SELECT *, ({time_bin_sql()}) AS horizon
            FROM eligible_trades
            WHERE yes_price BETWEEN 5 AND 95
              AND size_bin IN (0, 3)
              AND ticker IN (SELECT ticker FROM market_counts)
        )
        SELECT ticker, event_ticker, horizon, size_bin, yes_price, outcome,
               SUM(quantity) AS contracts
        FROM filtered
        WHERE horizon BETWEEN {FIRST_HORIZON} AND {LAST_HORIZON}
        GROUP BY ticker, event_ticker, horizon, size_bin, yes_price, outcome
    """).df()


def slopes_from_histograms(weights):
    """Solve the ridge-logistic score equations for all bootstrap fits in a batch."""
    no = weights[..., 0]
    yes = weights[..., 1]
    total = yes + no
    intercept = np.zeros(weights.shape[:-2])
    slope = np.ones_like(intercept)
    for _ in range(80):
        predicted = expit(intercept[..., None] + slope[..., None] * LOG_ODDS)
        score = yes - total * predicted
        curvature = total * predicted * (1 - predicted)
        g0 = score.sum(axis=-1)
        g1 = (score * LOG_ODDS).sum(axis=-1) - slope / C_REG
        h00 = curvature.sum(axis=-1)
        h01 = (curvature * LOG_ODDS).sum(axis=-1)
        h11 = (curvature * LOG_ODDS**2).sum(axis=-1) + 1 / C_REG
        determinant = h00 * h11 - h01**2
        if np.any(determinant <= 0):
            raise ValueError("A bootstrap sample has a singular logistic fit.")
        da = (h11 * g0 - h01 * g1) / determinant
        db = (h00 * g1 - h01 * g0) / determinant
        damping = np.maximum(1, np.maximum(np.abs(da), np.abs(db)))
        intercept += da / damping
        slope += db / damping
        if max(np.abs(da).max(), np.abs(db).max()) < 1e-9:
            return slope
    raise RuntimeError("A bootstrap logistic fit failed to converge.")


def contrast(slopes):
    return (slopes[..., 1] - slopes[..., 0]).mean(axis=-1)


def cluster_bootstrap(data, cluster_key, draws, seed):
    cluster, identifiers = pd.factorize(data[cluster_key], sort=True)
    if np.any(cluster < 0):
        raise ValueError(f"Missing {cluster_key} identifiers.")
    size = data["size_bin"].eq(3).astype(int)
    cell = ((data["horizon"] - FIRST_HORIZON) * 2 + size) * len(PRICES)
    cell = (cell + data["yes_price"] - PRICES[0]) * 2 + data["outcome"]
    n_clusters = len(identifiers)
    shape = (len(HORIZONS), 2, len(PRICES), 2)
    by_cluster = csr_matrix(
        (data["contracts"].to_numpy(float), (cell, cluster)),
        shape=(int(np.prod(shape)), n_clusters),
    )
    full_sample = np.asarray(by_cluster.sum(axis=1)).reshape(shape)
    fit = slopes_from_histograms(full_sample)
    for horizon in range(len(HORIZONS)):
        for group in range(2):
            weights = full_sample[horizon, group].reshape(-1)
            keep = weights > 0
            reference = fit_logistic(
                np.repeat(PRICES, 2)[keep],
                np.tile([0, 1], len(PRICES))[keep],
                weights[keep],
            )
            if reference is None or abs(reference[0] - fit[horizon, group]) > 0.003:
                raise ValueError("The bootstrap solver disagrees with the reference logistic fit.")

    rng = np.random.default_rng(seed)
    probabilities = np.full(n_clusters, 1 / n_clusters)
    estimates = []
    for start in range(0, draws, 64):
        n = min(64, draws - start)
        sampled = rng.multinomial(n_clusters, probabilities, size=n)
        weights = (by_cluster @ sampled.T).T.reshape((n,) + shape)
        estimates.extend(contrast(slopes_from_histograms(weights)))
    lo, hi = np.percentile(estimates, [2.5, 97.5])
    return dict(n_clusters=n_clusters, n_draws=draws, estimate=float(contrast(fit)),
                lower_95=float(lo), upper_95=float(hi))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2718)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")

    results = []
    with duckdb.connect() as conn:
        conn.execute("SET threads TO 4")
        for platform in ("Kalshi", "Polymarket"):
            data = political_trade_histograms(conn, platform)
            print(f"{platform}: {len(data):,} price-by-cluster cells")
            levels = ("ticker", "event_ticker") if platform == "Kalshi" else ("ticker",)
            for cluster_key in levels:
                row = dict(platform=platform, cluster="Market" if cluster_key == "ticker" else "Event")
                row.update(cluster_bootstrap(data, cluster_key, args.draws, args.seed + len(results)))
                results.append(row)
                print(row)

    output = OUTPUT_DIR / "cross_platform" / "politics_common_horizon_clustered.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output, index=False)


if __name__ == "__main__":
    main()
