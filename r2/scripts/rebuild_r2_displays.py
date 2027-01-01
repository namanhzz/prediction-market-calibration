"""Rebuild manuscript graphics and the Kalshi values shown in Tables 4 and 5."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BIN_LABELS, CROSS_PLATFORM_DOMAINS, DOMAINS, OUTPUT_DIR, SIZE_LABELS
from src.plotting import (
    fig_cross_platform_trajectories,
    fig_hero_decomposition,
    fig_observed_vs_fitted,
    fig_posterior_predictive,
    fig_scale_effect_comparison,
    fig_slope_trajectories,
    fig_whale_effect,
)
from scripts.generate_figures import fig_reliability_curves


def table5_data(grid, pooled_by_size):
    """Combine pooled size fits with the equal-horizon Eq. (10) contrast."""
    domains = ["Politics", "Sports", "Crypto", "Finance", "Weather", "Entertainment"]
    expected = pd.MultiIndex.from_product([domains, BIN_LABELS], names=["domain", "time_bin"])
    cells = grid.pivot(index=["domain", "time_bin"], columns="size_bin", values="slope_b")
    cells = cells.reindex(index=expected, columns=SIZE_LABELS)
    if cells.isna().any().any():
        raise ValueError("Table 5 requires all nine horizons in each size and domain.")
    contrasts = (cells["Large"] - cells["Single"]).groupby(level="domain").mean()
    table = pooled_by_size.pivot(index="domain", columns="size_bin", values="slope_b")
    table = table.reindex(index=domains, columns=SIZE_LABELS)
    if table.isna().any().any():
        raise ValueError("Table 5 requires all four pooled size fits per domain.")
    return table.assign(mean_Large_minus_Single=contrasts)


def main():
    kalshi = OUTPUT_DIR / "kalshi"
    pol = OUTPUT_DIR / "cross_platform"
    bayes = OUTPUT_DIR / "bayesian"
    slopes = pd.read_csv(kalshi / "calibration_matrix_decomposed.csv")
    pooled = pd.read_csv(kalshi / "calibration_slopes_by_domain_time.csv")
    pooled_by_size = pd.read_csv(kalshi / "calibration_slopes_by_domain_size.csv")
    pm_pooled = pd.read_csv(pol / "polymarket_slopes_by_domain_time.csv")
    pm_pooled_by_size = pd.read_csv(pol / "polymarket_slopes_by_domain_size.csv")
    ppc = pd.read_csv(bayes / "posterior_predictive_cells.csv")

    sizes = slopes.groupby(["domain", "time_bin"])["size_bin"].nunique()
    if len(sizes) != len(DOMAINS) * len(BIN_LABELS) or not (sizes == 4).all():
        raise ValueError("Figure 1 requires a complete Kalshi domain-horizon-size grid.")
    flags = ppc["observed"].between(ppc["lower_95"], ppc["upper_95"])
    if not flags.equals(ppc["within_95"]):
        raise ValueError("A predictive coverage flag does not match the plotted interval.")
    coverage = pd.read_csv(bayes / "bayesian_ppc_coverage.csv").set_index("domain")
    for domain, group in ppc.groupby("domain"):
        if int(group["within_95"].sum()) != coverage.loc[domain, "within"]:
            raise ValueError(f"Coverage mismatch for {domain}.")
    if int(flags.sum()) != coverage.loc["ALL", "within"] or len(flags) != coverage.loc["ALL", "n_cells"]:
        raise ValueError("The predictive intervals and reported coverage disagree.")

    table = pooled.pivot(index="domain", columns="time_bin", values="slope_b")
    table = table.loc[["Politics", "Sports", "Crypto", "Finance", "Weather", "Entertainment"], BIN_LABELS]
    if table.isna().any().any():
        raise ValueError("Missing pooled slope for Table 4.")
    weighting = pd.read_csv(kalshi / "weighting_comparison.csv").set_index(["domain", "time_bin"])
    primary = pooled.set_index(["domain", "time_bin"])["slope_b"]
    if not np.allclose(primary, weighting.loc[primary.index, "slope_contract_weighted"], rtol=0, atol=0.000051):
        raise ValueError("The pooled Kalshi estimates do not agree with the contract-weighted fits.")

    output = OUTPUT_DIR / "r2_displays"
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "table4_kalshi.csv", float_format="%.2f")
    table5_data(slopes, pooled_by_size).to_csv(output / "table5_kalshi.csv")
    fig_slope_trajectories(slopes, str(output / "figure1_r2"))
    fig_cross_platform_trajectories(
        pm_pooled, pooled, str(output / "figure2_r2"), CROSS_PLATFORM_DOMAINS
    )
    fig_reliability_curves(output / "figure8_reliability", copy_to_manuscript=False)
    fig_hero_decomposition(slopes, str(output / "figure4_r2_decomposition"))
    fig_observed_vs_fitted(slopes, str(output / "figure3_observed_vs_fitted"))
    fig_whale_effect(slopes, str(output / "figure4_whale_effect"))
    fig_scale_effect_comparison(pooled_by_size, pm_pooled_by_size, str(output / "figure7_cross_platform_scale"))
    fig_posterior_predictive(ppc, str(output / "figure8_r2"))
    print(f"Rebuilt the eight manuscript figures and {table.size} Table 4 cells.")
    print("Rebuilt Table 5 with the Eq. (10) contrast in the last column.")
    print(f"Figure 8 and the coverage table agree on {int(flags.sum())} of {len(flags)} slopes.")


if __name__ == "__main__":
    main()
