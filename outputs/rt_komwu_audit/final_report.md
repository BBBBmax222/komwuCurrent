# Final comparative report

This run uses the restored sequence-form/treeplex KOMWU backbone and summarizes both the pilot search and the selected long-run evaluations.

## Executive summary

- Best family by mean exploitability AUC: **komwu_global_eo** with selected config `eta=0.6, lambda0=2.0`.
- Mean exploitability improved from **0.212682** to **0.005697** for the best family.
- Runner-up: **komwu** with mean exploitability AUC **2.181827**.
- Evaluated games: random_seed_3, random_seed_4.

## Run configuration

- `game`: `random`
- `num_random_games`: `2`
- `max_depth`: `4`
- `chance_branching`: `2`
- `player_branching`: `2`
- `infoset_merge_prob`: `0.3`
- `payoff_scale`: `1.0`
- `pilot_iterations`: `12`
- `long_iterations`: `40`
- `log_every`: `4`
- `seed`: `3`
- `output_dir`: `outputs/rt_komwu_audit`

## Long-run ranking

| Rank | Family | Selected config | Initial exploitability | Final exploitability | Improvement | Mean AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | komwu_global_eo | eta=0.6, lambda0=2.0 | 0.212682 | 0.005697 | 0.206985 | 1.982642 |
| 2 | komwu | eta=0.6 | 0.227484 | 0.005552 | 0.221932 | 2.181827 |

## Overview plots

![Mean exploitability log](overview/comparison_exploitability_log.svg)
![Mean exploitability linear](overview/comparison_exploitability_linear.svg)
![Median exploitability log](overview/comparison_exploitability_median_log.svg)
![Median exploitability linear](overview/comparison_exploitability_median_linear.svg)
![Mean raw gradient norm](overview/comparison_raw_gradient_norm.svg)
![Mean expected payoff](overview/comparison_expected_payoff.svg)
![Final exploitability bar chart](overview/comparison_final_exploitability_bar.svg)
![Pilot winners](pilot_winners.svg)

## Pilot sweep summary

### komwu
Chosen config: `eta=0.6`.

| Config | Mean current-profile exploitability | Mean final exploitability | Mean exploitability AUC |
| --- | --- | --- | --- |
| eta=0.6 | 0.146203 | 0.072461 | 1.539638 |
| eta=0.3 | 0.196801 | 0.147827 | 2.138254 |
| eta=0.1 | 0.238362 | 0.221942 | 2.614743 |

### komwu_global_eo
Chosen config: `eta=0.6, lambda0=2.0`.

| Config | Mean current-profile exploitability | Mean final exploitability | Mean exploitability AUC |
| --- | --- | --- | --- |
| eta=0.6, lambda0=2.0 | 0.132693 | 0.064476 | 1.385689 |
| eta=0.6, lambda0=1.0 | 0.146203 | 0.072461 | 1.539638 |
| eta=0.6, lambda0=0.5 | 0.153585 | 0.077234 | 1.624360 |
| eta=0.3, lambda0=2.0 | 0.187867 | 0.139253 | 2.036543 |
| eta=0.3, lambda0=1.0 | 0.196801 | 0.147827 | 2.138254 |
| eta=0.3, lambda0=0.5 | 0.201369 | 0.152400 | 2.190136 |
| eta=0.1, lambda0=2.0 | 0.235392 | 0.218667 | 2.581715 |
| eta=0.1, lambda0=1.0 | 0.238362 | 0.221942 | 2.614743 |
| eta=0.1, lambda0=0.5 | 0.239836 | 0.223572 | 2.631102 |

## Per-game long-run summaries

### random_seed_3

| Family | Config | Initial exploitability | Final exploitability | Improvement | AUC |
| --- | --- | --- | --- | --- | --- |
| komwu_global_eo | eta=0.6, lambda0=2.0 | 0.272762 | 0.003126 | 0.269636 | 2.020662 |
| komwu | eta=0.6 | 0.296550 | 0.002825 | 0.293725 | 2.259052 |

#### komwu_global_eo plots on random_seed_3
![komwu_global_eo exploitability linear](komwu_global_eo/random_seed_3/komwu_global_eo_exploitability_linear.svg)
![komwu_global_eo exploitability log](komwu_global_eo/random_seed_3/komwu_global_eo_exploitability_log.svg)
![komwu_global_eo raw gradient norm](komwu_global_eo/random_seed_3/komwu_global_eo_raw_gradient_norm.svg)
![komwu_global_eo expected payoff](komwu_global_eo/random_seed_3/komwu_global_eo_expected_payoff.svg)

#### komwu plots on random_seed_3
![komwu exploitability linear](komwu/random_seed_3/komwu_exploitability_linear.svg)
![komwu exploitability log](komwu/random_seed_3/komwu_exploitability_log.svg)
![komwu raw gradient norm](komwu/random_seed_3/komwu_raw_gradient_norm.svg)
![komwu expected payoff](komwu/random_seed_3/komwu_expected_payoff.svg)

### random_seed_4

| Family | Config | Initial exploitability | Final exploitability | Improvement | AUC |
| --- | --- | --- | --- | --- | --- |
| komwu_global_eo | eta=0.6, lambda0=2.0 | 0.152602 | 0.008267 | 0.144335 | 1.944621 |
| komwu | eta=0.6 | 0.158419 | 0.008279 | 0.150140 | 2.104601 |

#### komwu_global_eo plots on random_seed_4
![komwu_global_eo exploitability linear](komwu_global_eo/random_seed_4/komwu_global_eo_exploitability_linear.svg)
![komwu_global_eo exploitability log](komwu_global_eo/random_seed_4/komwu_global_eo_exploitability_log.svg)
![komwu_global_eo raw gradient norm](komwu_global_eo/random_seed_4/komwu_global_eo_raw_gradient_norm.svg)
![komwu_global_eo expected payoff](komwu_global_eo/random_seed_4/komwu_global_eo_expected_payoff.svg)

#### komwu plots on random_seed_4
![komwu exploitability linear](komwu/random_seed_4/komwu_exploitability_linear.svg)
![komwu exploitability log](komwu/random_seed_4/komwu_exploitability_log.svg)
![komwu raw gradient norm](komwu/random_seed_4/komwu_raw_gradient_norm.svg)
![komwu expected payoff](komwu/random_seed_4/komwu_expected_payoff.svg)

