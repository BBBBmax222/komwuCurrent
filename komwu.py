from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import math

from game import Game


ArrayDict = Dict[str, List[float]]


def vec_add(a: List[float], b: List[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]


def vec_sub(a: List[float], b: List[float]) -> List[float]:
    return [x - y for x, y in zip(a, b)]


def vec_scale(a: List[float], scalar: float) -> List[float]:
    return [scalar * x for x in a]


def vec_dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def vec_norm(a: List[float]) -> float:
    return math.sqrt(vec_dot(a, a))


def softmax(logits: List[float]) -> List[float]:
    peak = max(logits)
    exps = [math.exp(x - peak) for x in logits]
    total = sum(exps)
    return [x / total for x in exps]


@dataclass
class RTConfig:
    tau: float = 0.0
    schedule: str = "constant"
    ref_refresh: int = 0
    ref_mix: float = 1.0
    log_epsilon: float = 1e-12
    step_factor: float = 0.5
    step_period: int = 50

    def tau_at(self, iteration: int, horizon: int) -> float:
        if self.tau == 0.0:
            return 0.0
        t = max(iteration, 1)
        if self.schedule == "constant":
            return self.tau
        frac = min(1.0, t / max(horizon, 1))
        if self.schedule == "linear":
            return self.tau * (1.0 - frac)
        if self.schedule == "exp":
            return self.tau * math.exp(-3.0 * frac)
        if self.schedule == "inverse":
            return self.tau / (1.0 + frac * horizon)
        if self.schedule == "inverse_sqrt":
            return self.tau / math.sqrt(1.0 + frac * horizon)
        if self.schedule == "step":
            return self.tau * (self.step_factor ** (t // max(self.step_period, 1)))
        if self.schedule == "cosine":
            return self.tau * 0.5 * (1.0 + math.cos(math.pi * frac))
        raise ValueError(f"Unknown tau schedule: {self.schedule}")


class BehavioralKOMWU:
    def __init__(self, game: Game, player: int, eta: float, optimism_mode: str = "none", lambda0: float = 0.0, depth_alpha: float = 1.0, reach_beta: float = 1.0, reach_clip=(1e-4, 1.0), gate_threshold: float = 0.0, cyclic_block: int = 1, reset_on_refresh: bool = False, rt_config: Optional[RTConfig] = None):
        self.game = game
        self.player = player
        self.eta = eta
        self.optimism_mode = optimism_mode
        self.lambda0 = lambda0
        self.depth_alpha = depth_alpha
        self.reach_beta = reach_beta
        self.reach_clip = reach_clip
        self.gate_threshold = gate_threshold
        self.cyclic_block = max(1, cyclic_block)
        self.reset_on_refresh = reset_on_refresh
        self.rt_config = rt_config or RTConfig()
        self.infosets = game.infosets_by_player[player]
        self.logits: ArrayDict = {info.infoset_id: [0.0] * len(info.action_names) for info in self.infosets}
        self.policy: ArrayDict = {k: softmax(v) for k, v in self.logits.items()}
        self.reference_policy: ArrayDict = {k: list(v) for k, v in self.policy.items()}
        self.last_raw_gradient: ArrayDict = {k: [0.0] * len(v) for k, v in self.policy.items()}
        self.last_effective_gradient: ArrayDict = {k: [0.0] * len(v) for k, v in self.policy.items()}
        self.last_bonus: ArrayDict = {k: [0.0] * len(v) for k, v in self.policy.items()}
        self.last_tau = 0.0

    def current_policy(self) -> ArrayDict:
        return {k: list(v) for k, v in self.policy.items()}

    def reset_optimism_memory(self) -> None:
        for key in self.last_effective_gradient:
            self.last_effective_gradient[key] = [0.0] * len(self.last_effective_gradient[key])

    def maybe_refresh_reference(self, iteration: int) -> bool:
        freq = self.rt_config.ref_refresh
        if freq <= 0 or iteration <= 1 or iteration % freq != 0:
            return False
        mix = self.rt_config.ref_mix
        for key, probs in self.policy.items():
            mixed = [(1.0 - mix) * old + mix * cur for old, cur in zip(self.reference_policy[key], probs)]
            total = sum(mixed)
            self.reference_policy[key] = [x / total for x in mixed]
        if self.reset_on_refresh:
            self.reset_optimism_memory()
        return True

    def _local_lambda(self, current: List[float], previous: List[float], reach: float, depth: int, iteration: int) -> float:
        mode = self.optimism_mode
        if mode in ("none", "global"):
            return self.lambda0
        if mode == "depth_scaled":
            return self.lambda0 / ((1.0 + depth) ** self.depth_alpha)
        if mode == "reach_scaled":
            lo, hi = self.reach_clip
            clipped = min(hi, max(lo, reach))
            return self.lambda0 * (clipped ** self.reach_beta)
        if mode == "predictive_gated":
            denom = vec_norm(current) * vec_norm(previous)
            cosine = 0.0 if denom <= 0 else vec_dot(current, previous) / denom
            cosine = max(0.0, cosine)
            gated = cosine if cosine >= self.gate_threshold else 0.0
            return self.lambda0 * gated
        if mode == "anchor_reset":
            return self.lambda0 / ((1.0 + depth) ** self.depth_alpha)
        if mode == "depth_cyclic":
            return self.lambda0 if (depth % self.cyclic_block) == (iteration % self.cyclic_block) else 0.0
        raise ValueError(f"Unknown optimism mode: {mode}")

    def compute_effective_gradient(self, raw_gradient: ArrayDict, reach: Dict[str, float], iteration: int, horizon: int):
        tau_t = self.rt_config.tau_at(iteration, horizon)
        eff: ArrayDict = {}
        lambdas: Dict[str, float] = {}
        for info in self.infosets:
            key = info.infoset_id
            probs = self.policy[key]
            ref = self.reference_policy[key]
            eps = self.rt_config.log_epsilon
            bonus = [tau_t * (math.log(max(eps, p)) - math.log(max(eps, r))) for p, r in zip(probs, ref)]
            self.last_bonus[key] = bonus
            g_eff = vec_add(raw_gradient[key], bonus)
            prev = self.last_effective_gradient[key]
            lam = self._local_lambda(g_eff, prev, reach.get(key, 0.0), info.depth, iteration)
            eff[key] = vec_add(g_eff, vec_scale(vec_sub(g_eff, prev), lam))
            lambdas[key] = lam
        if abs(tau_t - self.last_tau) > 1e-12 and self.reset_on_refresh:
            self.reset_optimism_memory()
        self.last_tau = tau_t
        return eff, lambdas, tau_t

    def observe(self, raw_gradient: ArrayDict, reach: Dict[str, float], iteration: int, horizon: int) -> dict:
        self.maybe_refresh_reference(iteration)
        effective_gradient, lambdas, tau_t = self.compute_effective_gradient(raw_gradient, reach, iteration, horizon)
        raw_norm_sq = 0.0
        bonus_norm_sq = 0.0
        residual_sq = 0.0
        for key, direction in effective_gradient.items():
            self.logits[key] = vec_add(self.logits[key], vec_scale(direction, self.eta))
            self.policy[key] = softmax(self.logits[key])
            raw_norm_sq += vec_dot(raw_gradient[key], raw_gradient[key])
            bonus_norm_sq += vec_dot(self.last_bonus[key], self.last_bonus[key])
            diff = vec_sub(vec_add(raw_gradient[key], self.last_bonus[key]), self.last_effective_gradient[key])
            residual_sq += vec_dot(diff, diff)
            self.last_raw_gradient[key] = list(raw_gradient[key])
            self.last_effective_gradient[key] = vec_add(raw_gradient[key], self.last_bonus[key])
        mean_lambda = sum(lambdas.values()) / len(lambdas) if lambdas else 0.0
        return {
            "raw_gradient_norm": math.sqrt(raw_norm_sq),
            "rt_bonus_norm": math.sqrt(bonus_norm_sq),
            "optimism_residual_norm": math.sqrt(residual_sq),
            "tau_t": tau_t,
            "mean_lambda": mean_lambda,
        }


class PredictiveRMPlus:
    def __init__(self, game: Game, player: int, optimism_strength: float = 0.0):
        self.game = game
        self.player = player
        self.optimism_strength = optimism_strength
        self.infosets = game.infosets_by_player[player]
        self.regret_sum: ArrayDict = {info.infoset_id: [0.0] * len(info.action_names) for info in self.infosets}
        self.strategy: ArrayDict = {info.infoset_id: [1.0 / len(info.action_names)] * len(info.action_names) for info in self.infosets}
        self.last_gradient: ArrayDict = {k: [0.0] * len(v) for k, v in self.strategy.items()}

    def current_policy(self) -> ArrayDict:
        return {k: list(v) for k, v in self.strategy.items()}

    def observe(self, raw_gradient: ArrayDict, reach: Dict[str, float], iteration: int, horizon: int) -> dict:
        raw_sq = 0.0
        residual_sq = 0.0
        for info in self.infosets:
            key = info.infoset_id
            g = raw_gradient[key]
            pred = vec_add(g, vec_scale(vec_sub(g, self.last_gradient[key]), self.optimism_strength))
            baseline = vec_dot(self.strategy[key], pred)
            centered = [val - baseline for val in pred]
            self.regret_sum[key] = [max(0.0, old + delta) for old, delta in zip(self.regret_sum[key], centered)]
            total = sum(self.regret_sum[key])
            if total > 0:
                self.strategy[key] = [val / total for val in self.regret_sum[key]]
            else:
                self.strategy[key] = [1.0 / len(self.regret_sum[key])] * len(self.regret_sum[key])
            raw_sq += vec_dot(g, g)
            d = vec_sub(g, self.last_gradient[key])
            residual_sq += vec_dot(d, d)
            self.last_gradient[key] = list(g)
        return {
            "raw_gradient_norm": math.sqrt(raw_sq),
            "rt_bonus_norm": 0.0,
            "optimism_residual_norm": math.sqrt(residual_sq),
            "tau_t": 0.0,
            "mean_lambda": self.optimism_strength,
        }
