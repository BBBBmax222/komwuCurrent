# Final comparative report

This report collects the winner-selected long-run comparisons into one easy-to-find bundle.

## Ranking by mean exploitability AUC

1. **predictive_rm_plus** — mean final exploitability 0.000000, mean AUC 0.000000.
2. **rt_komwu_global_eo** — mean final exploitability 0.000000, mean AUC 0.914807.
3. **rt_komwu_reach_scaled_local_eo** — mean final exploitability 0.000000, mean AUC 0.999303.
4. **rt_komwu_depth_cyclic_local_eo** — mean final exploitability 0.000000, mean AUC 1.006048.
5. **rt_komwu_depth_scaled_local_eo** — mean final exploitability 0.000000, mean AUC 1.016742.
6. **rt_komwu_anchor_reset_local_eo** — mean final exploitability 0.000000, mean AUC 1.077446.
7. **rt_komwu_predictive_gated_local_eo** — mean final exploitability 0.000000, mean AUC 1.077475.
8. **rt_komwu** — mean final exploitability 0.000000, mean AUC 1.199732.
9. **komwu_global_eo** — mean final exploitability 0.011815, mean AUC 2.156240.
10. **komwu** — mean final exploitability 0.012249, mean AUC 2.321937.

## Overview plots

Open the files in `overview/` for the easiest side-by-side comparison:

- `overview/comparison_exploitability_log.svg`
- `overview/comparison_exploitability_linear.svg`
- `overview/comparison_tau.svg`
- `overview/comparison_bonus_ratio.svg`

## Embedded plots

### Exploitability (log scale)

![Comparative exploitability log](overview/comparison_exploitability_log.svg)

### Exploitability (linear scale)

![Comparative exploitability linear](overview/comparison_exploitability_linear.svg)

### Tau schedules

![Comparative tau](overview/comparison_tau.svg)

### RT bonus ratio

![Comparative bonus ratio](overview/comparison_bonus_ratio.svg)

## Per-family folders

Detailed per-game outputs remain available in each family subdirectory, but the overview plots above are intended to be the main entry point.
