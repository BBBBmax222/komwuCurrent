from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import math

from game import Treeplex


def logsumexp(values: List[float]) -> float:
    peak = max(values)
    return peak + math.log(sum(math.exp(v - peak) for v in values))


class Komwu:
    """Faithful treeplex/sequence-form KOMWU backbone using the old b -> x recursion."""

    def __init__(self, tpx: Treeplex, eta: float = 0.3):
        self.tpx = tpx
        self.eta = float(eta)
        self.last_gradient = [0.0] * tpx.n_sequences
        self.b = [0.0] * tpx.n_sequences
        self.sum_gradients = [0.0] * tpx.n_sequences
        self.sum_ev = 0.0
        self._compute_x()

    def next_strategy(self) -> List[float]:
        return list(self.x)

    def observe_gradient(self, gradient: List[float]) -> None:
        g_t = list(gradient)
        for i in range(len(g_t)):
            self.sum_gradients[i] += g_t[i]
        self.sum_ev += sum(g_t[i] * self.x[i] for i in range(len(g_t)))
        d_t = [(2.0 * g_t[i]) - self.last_gradient[i] for i in range(len(g_t))]
        self.b = [self.b[i] + self.eta * d_t[i] for i in range(len(self.b))]
        self._compute_x()
        self.last_gradient = g_t

    def _compute_x(self) -> None:
        k_values: Dict[str, float] = {}
        for info in self.tpx.infosets:
            terms = []
            for seq in range(info.start_sequence_id, info.end_sequence_id + 1):
                child_sum = sum(k_values[child.infoset_id] for child in self.tpx.children[seq])
                terms.append(self.b[seq] + child_sum)
            k_values[info.infoset_id] = logsumexp(terms)

        y = [0.0] * self.tpx.n_sequences
        for info in reversed(self.tpx.infosets):
            parent_y = y[info.parent_sequence_id]
            info_k = k_values[info.infoset_id]
            for seq in range(info.start_sequence_id, info.end_sequence_id + 1):
                child_sum = sum(k_values[child.infoset_id] for child in self.tpx.children[seq])
                y[seq] = parent_y + self.b[seq] + child_sum - info_k
        self.x = [math.exp(v) for v in y]
        assert self.tpx.is_sf_strategy(self.x), "invalid sequence-form strategy"


class KomwuEO(Komwu):
    def __init__(self, tpx: Treeplex, eta: float = 0.3, L: float = 1.0):
        super().__init__(tpx, eta=eta)
        self.L = float(L)

    def observe_gradient(self, gradient: List[float]) -> None:
        g_t = list(gradient)
        for i in range(len(g_t)):
            self.sum_gradients[i] += g_t[i]
        self.sum_ev += sum(g_t[i] * self.x[i] for i in range(len(g_t)))
        d_t = [((self.L + 1.0) * g_t[i]) - (self.L * self.last_gradient[i]) for i in range(len(g_t))]
        self.b = [self.b[i] + self.eta * d_t[i] for i in range(len(self.b))]
        self._compute_x()
        self.last_gradient = g_t


@dataclass
class SequencePolicySnapshot:
    sequence: List[float]
    behavior: Dict[str, List[float]]
