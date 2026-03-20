# RT + localized EO audit and experiment report

## Audit findings

- The original repo only tracked `komwu.py` and `run_algorithms.py`.
- `game.py`, `cfr.py`, `find_cce.py`, and `tune_komwu_grid.py` were missing even though the task referred to them.
- `run_algorithms.py` imported `game.Game`, so the original repo was broken at import time.
- The old runner hardcoded `game_instances/K23.game` in its config block.
- The original code had no RT shaping, no localized EO variants, no random 2p0s testbed, and no experiment harness for pilot-search-plus-long-run workflows.

## Implementation summary

- Added a clean in-memory 2p0s EFG API plus a seeded random-game generator.
- Added behavioral dilated-entropy-style KOMWU with original-game current-profile exploitability evaluation.
- Added RT shaping with local behavioral log-prob bonuses and localized optimism variants.
- Added a predictive RM+/CFR-style sanity baseline.
- Added JSON and SVG output generation plus a markdown experiment report.

## Pilot winners

- **komwu** winner: `{'family': 'komwu', 'eta': 0.3, 'lambda0': 0.0, 'tau': 0.0, 'tau_schedule': 'constant', 'rt_refresh': 0, 'ref_mix': 1.0, 'depth_alpha': 1.0, 'reach_beta': 1.0, 'gate_threshold': 0.0, 'reset_on_refresh': False, 'cyclic_block': 1}` with pilot mean exploitability 0.147663.
- **komwu_global_eo** winner: `{'family': 'komwu_global_eo', 'eta': 0.3, 'lambda0': 0.7, 'tau': 0.0, 'tau_schedule': 'constant', 'rt_refresh': 0, 'ref_mix': 1.0, 'depth_alpha': 1.0, 'reach_beta': 1.0, 'gate_threshold': 0.0, 'reset_on_refresh': False, 'cyclic_block': 1}` with pilot mean exploitability 0.135790.
- **rt_komwu** winner: `{'family': 'rt_komwu', 'eta': 0.3, 'lambda0': 0.0, 'tau': 0.6, 'tau_schedule': 'constant', 'rt_refresh': 0, 'ref_mix': 0.5, 'depth_alpha': 1.0, 'reach_beta': 1.0, 'gate_threshold': 0.0, 'reset_on_refresh': False, 'cyclic_block': 1}` with pilot mean exploitability 0.119626.
- **rt_komwu_global_eo** winner: `{'family': 'rt_komwu_global_eo', 'eta': 0.3, 'lambda0': 0.7, 'tau': 0.6, 'tau_schedule': 'constant', 'rt_refresh': 0, 'ref_mix': 0.5, 'depth_alpha': 1.0, 'reach_beta': 1.0, 'gate_threshold': 0.0, 'reset_on_refresh': False, 'cyclic_block': 1}` with pilot mean exploitability 0.098330.
- **rt_komwu_depth_scaled_local_eo** winner: `{'family': 'rt_komwu_depth_scaled_local_eo', 'eta': 0.3, 'lambda0': 0.7, 'tau': 0.6, 'tau_schedule': 'constant', 'rt_refresh': 0, 'ref_mix': 0.5, 'depth_alpha': 0.5, 'reach_beta': 1.0, 'gate_threshold': 0.0, 'reset_on_refresh': False, 'cyclic_block': 1}` with pilot mean exploitability 0.106195.
- **rt_komwu_reach_scaled_local_eo** winner: `{'family': 'rt_komwu_reach_scaled_local_eo', 'eta': 0.3, 'lambda0': 0.7, 'tau': 0.6, 'tau_schedule': 'constant', 'rt_refresh': 0, 'ref_mix': 0.5, 'depth_alpha': 1.0, 'reach_beta': 0.5, 'gate_threshold': 0.0, 'reset_on_refresh': False, 'cyclic_block': 1}` with pilot mean exploitability 0.105099.
- **rt_komwu_predictive_gated_local_eo** winner: `{'family': 'rt_komwu_predictive_gated_local_eo', 'eta': 0.3, 'lambda0': 0.7, 'tau': 0.6, 'tau_schedule': 'constant', 'rt_refresh': 0, 'ref_mix': 0.5, 'depth_alpha': 1.0, 'reach_beta': 1.0, 'gate_threshold': 0.0, 'reset_on_refresh': False, 'cyclic_block': 1}` with pilot mean exploitability 0.112093.
- **rt_komwu_anchor_reset_local_eo** winner: `{'family': 'rt_komwu_anchor_reset_local_eo', 'eta': 0.3, 'lambda0': 0.7, 'tau': 0.6, 'tau_schedule': 'constant', 'rt_refresh': 20, 'ref_mix': 0.5, 'depth_alpha': 1.0, 'reach_beta': 1.0, 'gate_threshold': 0.0, 'reset_on_refresh': False, 'cyclic_block': 1}` with pilot mean exploitability 0.110786.
- **rt_komwu_depth_cyclic_local_eo** winner: `{'family': 'rt_komwu_depth_cyclic_local_eo', 'eta': 0.3, 'lambda0': 0.7, 'tau': 0.6, 'tau_schedule': 'constant', 'rt_refresh': 0, 'ref_mix': 0.5, 'depth_alpha': 1.0, 'reach_beta': 1.0, 'gate_threshold': 0.0, 'reset_on_refresh': False, 'cyclic_block': 2}` with pilot mean exploitability 0.104290.
- **predictive_rm_plus** winner: `{'family': 'predictive_rm_plus', 'eta': 0.0, 'lambda0': 0.0, 'tau': 0.0, 'tau_schedule': 'constant', 'rt_refresh': 0, 'ref_mix': 1.0, 'depth_alpha': 1.0, 'reach_beta': 1.0, 'gate_threshold': 0.0, 'reset_on_refresh': False, 'cyclic_block': 1}` with pilot mean exploitability 0.000000.

## Long-run results

- **komwu**: mean final exploitability = 0.012249; mean AUC = 2.321937.
- **komwu_global_eo**: mean final exploitability = 0.011815; mean AUC = 2.156240.
- **rt_komwu**: mean final exploitability = 0.000000; mean AUC = 1.199732.
- **rt_komwu_global_eo**: mean final exploitability = 0.000000; mean AUC = 0.914807.
- **rt_komwu_depth_scaled_local_eo**: mean final exploitability = 0.000000; mean AUC = 1.016742.
- **rt_komwu_reach_scaled_local_eo**: mean final exploitability = 0.000000; mean AUC = 0.999303.
- **rt_komwu_predictive_gated_local_eo**: mean final exploitability = 0.000000; mean AUC = 1.077475.
- **rt_komwu_anchor_reset_local_eo**: mean final exploitability = 0.000000; mean AUC = 1.077446.
- **rt_komwu_depth_cyclic_local_eo**: mean final exploitability = 0.000000; mean AUC = 1.006048.
- **predictive_rm_plus**: mean final exploitability = 0.000000; mean AUC = 0.000000.

## Interpretation prompts

- Compare `komwu_global_eo` to the localized RT+EO variants to test whether global EO fails because it is too coarse over the whole tree.
- Compare `rt_komwu` to the localized RT+EO families to test whether RT makes local optimism more useful than in plain KOMWU.
- Compare the localized EO families against one another on small versus larger random games to identify the most robust localization rule.
- Compare anchor-reset behavior to non-reset variants to test whether refreshing the RT anchor should reset optimism memory.
