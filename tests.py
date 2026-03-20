from __future__ import annotations

import math

from game import RandomEFGFactory, build_matching_pennies
from komwu import BehavioralKOMWU, RTConfig
from rt_komwu_experiment import FamilyConfig, run_family


def test_strategy_validity() -> None:
    game = build_matching_pennies()
    agent = BehavioralKOMWU(game, player=0, eta=0.3)
    profile = {0: agent.current_policy(), 1: game.initial_strategies()[1]}
    grads = game.local_gradients(0, profile)
    reaches = game.infoset_reach(0, profile)
    agent.observe(grads, reaches, 1, 10)
    for probs in agent.current_policy().values():
        assert all(p >= 0.0 for p in probs)
        assert math.isclose(sum(probs), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_exploitability_nonnegative() -> None:
    game = build_matching_pennies()
    assert game.exploitability(game.initial_strategies()) >= 0.0


def test_tau_schedules() -> None:
    cfg = RTConfig(tau=1.0, schedule="cosine")
    vals = [cfg.tau_at(i, 10) for i in range(1, 11)]
    assert vals[0] <= 1.0
    assert vals[-1] >= 0.0
    assert vals[-1] < vals[0]


def test_reproducibility_by_seed() -> None:
    g1 = RandomEFGFactory(4, 2, 2, 0.3, 1.0, seed=7).build()
    g2 = RandomEFGFactory(4, 2, 2, 0.3, 1.0, seed=7).build()
    assert len(g1.nodes) == len(g2.nodes)
    assert math.isclose(g1.expected_payoff(g1.initial_strategies()), g2.expected_payoff(g2.initial_strategies()))


def test_experiment_smoke() -> None:
    summary = run_family(build_matching_pennies(), FamilyConfig(family="rt_komwu_depth_scaled_local_eo", eta=0.3, lambda0=0.5, tau=0.2), iterations=12, log_every=2)
    assert summary["final_exploitability"] >= 0.0
    assert len(summary["history"]["tau"]) > 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
