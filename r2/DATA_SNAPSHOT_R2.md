# Polymarket data snapshot for the second revision

The revised Polymarket results use the following normalized inputs. Paths are relative to `DATA_DIR`.

| Input | Bytes | SHA-256 |
|---|---:|---|
| `unified/markets/polymarket.parquet` | 6,157,856 | `890090261543fa03f4c09012c50fb31c8e436f4335144cde8df3f0ec7c8ac645` |
| `unified/trades/polymarket_ctf.parquet` | 2,173,978,796 | `cb1dbf9713f521e87a3bea39d50338e1d3b9e2b084d1c3edffc8a96ec653df75` |

The earlier archive reports a cutoff date of 31 December 2025. The later scripts use 31 December 2025 at 16:59:59 UTC, the instant corresponding to 23:59:59 at UTC+07:00 in the original run. The timestamp is explicit in the current code so the execution sample is reproducible in other time zones.

| Quantity | Earlier extract | Later extract |
|---|---:|---:|
| Reported binary contracts in three domains | 113,483 | 124,881 |
| Reported coverage trades in three domains | 220.1 million | 219.4 million |
| Trades entering calibration, as reported | 220.1 million | 135.6 million |
| Reported binary contracts in Politics | 14,225 | 14,389 |
| Reported coverage trades in Politics | 45.7 million | 45.7 million |
| Politics pooled slope, arithmetic mean of seven horizons | 1.33 | 1.45 |
| Politics pooled slope, arithmetic mean across horizons of at least 12 hours | 1.45 | 1.49 |
| Politics Large-minus-Single difference, descriptive mean across nine horizons | +0.11 | +0.28 |

The earlier coverage table includes several resolution statuses and gives 81.1% resolved for Politics. The later coverage counts use finalized contracts with yes/no outcomes. The archive records 220.1 million both as the three-domain coverage total and in its description of the price-filtered estimation sample. The later estimation sample has 135.6 million trades across four domains, including 132.8 million in the three comparison domains. Reconstructing the earlier estimation sample would require the earlier transaction files.

The seven-horizon mean uses the 3–6h through 1mo+ bins. The earlier archived value of 1.313 weights those seven slopes by trade count. The matched arithmetic mean in the table is 1.3303. The nine-horizon size contrasts include the two shortest bins, which have uncertain timestamps. See `output/followup/polymarket_politics_snapshot_slopes.csv` for the seven matched values and `output/cross_platform/politics_common_horizon_clustered.csv` for the comparison over common horizons.

The main calibration sample uses common size intervals on both venues: exactly 1, 2–10, 11–100, and 101 or more. Under those intervals, 11,433,052 of 147,081,787 otherwise eligible Polymarket executions fall outside the bins. They represent 7.77% of the executions and 0.17% of eligible quantity. The coverage and alternative-bin estimates are in `output/followup/polymarket_size_bin_coverage.csv` and `output/followup/polymarket_size_bin_sensitivity.csv`.

In the pooled Politics comparison, the full-sample Large-minus-Single contrast is +0.1817 and the contract-clustered 95% interval is [−0.3110, +1.1222]. The mean of the 5,000 contrasts drawn in the bootstrap is +0.2098. The point estimate and draws use the same size intervals and the same eligibility rule. The observed contrast, draw mean, and interval are recorded separately in `output/cross_platform/polymarket_whale_clustered_bootstrap.csv`.

The two files listed above are available to the editorial office and designated for permanent archiving upon acceptance.

## Kalshi inputs

The companion `kalshi_input_manifest.csv` lists the 7,983 Kalshi Parquet files used for the descriptive calibration sample. It records each path relative to `DATA_DIR`, the byte count, and the SHA-256 digest. Run `python scripts/verify_kalshi_inputs.py` against the same `DATA_DIR` to check the inputs. The raw files are held separately from the replication supplement.

Past-close status denominators in the Kalshi coverage table and the associated diagnostic both use December 31, 2025 at 23:59:59 UTC. Execution queries retain the archived cutoff at 16:59:59 UTC. The descriptive calibration, political subgroup, median-horizon and seven-horizon clustered calculations screen for at least ten eligible pre-close executions per contract before filtering prices to 5–95 cents. The event-clustered first stage for the Bayesian model and the pooled clustered checks screen for at least ten in-range eligible executions. These screens define their respective samples even when the resulting rounded estimates coincide.
