from __future__ import annotations

import math

from game import RandomEFGFactory, build_matching_pennies
from komwu import Komwu
from rt_komwu_experiment import FamilyConfig, run_family


def test_treeplex_strategy_validity() -> None:
    game = build_matching_pennies()
    agent = Komwu(game.tpxs[0], eta=0.3)
    assert game.tpxs[0].is_sf_strategy(agent.next_strategy())


def test_exploitability_nonnegative() -> None:
    game = build_matching_pennies()
    assert game.exploitability(game.initial_strategies()) >= 0.0


def test_sequence_gradient_shape() -> None:
    game = build_matching_pennies()
    profile = game.initial_strategies()
    grad = game.utility_gradient(0, profile)
    assert len(grad) == game.tpxs[0].n_sequences


def test_reproducibility_by_seed() -> None:
    g1 = RandomEFGFactory(4, 2, 2, 0.3, 1.0, seed=7).build()
    g2 = RandomEFGFactory(4, 2, 2, 0.3, 1.0, seed=7).build()
    assert len(g1.nodes) == len(g2.nodes)
    assert math.isclose(g1.expected_payoff(g1.initial_strategies()), g2.expected_payoff(g2.initial_strategies()))


def test_experiment_smoke() -> None:
    summary = run_family(build_matching_pennies(), FamilyConfig(family='komwu', eta=0.3), iterations=8, log_every=2)
    assert summary['final_exploitability'] >= 0.0


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'PASS {name}')
