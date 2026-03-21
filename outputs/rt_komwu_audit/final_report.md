# Final comparative report

This report collects the winner-selected long-run comparisons into one easy-to-find bundle.

## Ranking by mean exploitability AUC

Win rates are computed from the final exploitability on each game, splitting ties equally among tied algorithms.

1. **predictive_rm_plus** — mean final exploitability 0.000000, median final exploitability 0.000000, mean AUC 0.000000, win rate 0.113.
2. **rt_komwu_global_eo** — mean final exploitability 0.000000, median final exploitability 0.000000, mean AUC 0.914807, win rate 0.113.
3. **rt_komwu_reach_scaled_local_eo** — mean final exploitability 0.000000, median final exploitability 0.000000, mean AUC 0.999303, win rate 0.113.
4. **rt_komwu_depth_cyclic_local_eo** — mean final exploitability 0.000000, median final exploitability 0.000000, mean AUC 1.006048, win rate 0.113.
5. **rt_komwu_depth_scaled_local_eo** — mean final exploitability 0.000000, median final exploitability 0.000000, mean AUC 1.016742, win rate 0.113.
6. **rt_komwu_anchor_reset_local_eo** — mean final exploitability 0.000000, median final exploitability 0.000000, mean AUC 1.077446, win rate 0.113.
7. **rt_komwu_predictive_gated_local_eo** — mean final exploitability 0.000000, median final exploitability 0.000000, mean AUC 1.077475, win rate 0.113.
8. **rt_komwu** — mean final exploitability 0.000000, median final exploitability 0.000000, mean AUC 1.199732, win rate 0.113.
9. **komwu_global_eo** — mean final exploitability 0.011815, median final exploitability 0.011815, mean AUC 2.156240, win rate 0.050.
10. **komwu** — mean final exploitability 0.012249, median final exploitability 0.012249, mean AUC 2.321937, win rate 0.050.

## Overview plots

Open the files in `overview/` for the easiest side-by-side comparison:

- `overview/comparison_exploitability_log.svg`
- `overview/comparison_exploitability_linear.svg`
- `overview/comparison_exploitability_median_log.svg`
- `overview/comparison_exploitability_median_linear.svg`
- `overview/comparison_tau.svg`
- `overview/comparison_bonus_ratio.svg`
- `overview/comparison_win_rates.svg`

## Embedded plots

### Exploitability (log scale)

![Comparative exploitability log](overview/comparison_exploitability_log.svg)

### Exploitability (linear scale)

![Comparative exploitability linear](overview/comparison_exploitability_linear.svg)

### Median exploitability (log scale)

![Median exploitability log](overview/comparison_exploitability_median_log.svg)

### Median exploitability (linear scale)

![Median exploitability linear](overview/comparison_exploitability_median_linear.svg)

### Tau schedules

![Comparative tau](overview/comparison_tau.svg)

### RT bonus ratio

![Comparative bonus ratio](overview/comparison_bonus_ratio.svg)

### End-of-run win rates

![Comparative win rates](overview/comparison_win_rates.svg)

## Per-family folders

Detailed per-game outputs remain available in each family subdirectory, but the overview plots above are intended to be the main entry point.
