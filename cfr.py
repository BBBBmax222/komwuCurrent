from __future__ import annotations

from dataclasses import dataclass

from game import Game
from komwu import PredictiveRMPlus


@dataclass
class PredictiveRMPlusConfig:
    optimism_strength: float = 0.5


class PredictiveRMPlusBaseline:
    def __init__(self, game: Game, config: PredictiveRMPlusConfig):
        self.game = game
        self.agents = {
            0: PredictiveRMPlus(game, 0, optimism_strength=config.optimism_strength),
            1: PredictiveRMPlus(game, 1, optimism_strength=config.optimism_strength),
        }

    def current_profile(self):
        return {p: agent.current_policy() for p, agent in self.agents.items()}
