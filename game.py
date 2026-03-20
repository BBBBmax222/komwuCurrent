from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import random


@dataclass
class Node:
    node_id: int
    player: int  # -1 terminal, -2 chance, else player index
    infoset: Optional[str] = None
    actions: Tuple[str, ...] = ()
    children: Dict[str, int] = field(default_factory=dict)
    chance_probs: Dict[str, float] = field(default_factory=dict)
    payoff: float = 0.0  # player 0 payoff at terminal
    depth: int = 0


@dataclass
class Infoset:
    infoset_id: str
    player: int
    action_names: Tuple[str, ...]
    node_ids: List[int] = field(default_factory=list)
    depth: int = 0
    parent_ids: List[int] = field(default_factory=list)


class Game:
    def __init__(self, nodes: Dict[int, Node], root_id: int = 0):
        self.nodes = nodes
        self.root_id = root_id
        self.n_players = 2
        self._infosets_by_player: Dict[int, List[Infoset]] = {0: [], 1: []}
        self._infoset_lookup: Dict[str, Infoset] = {}
        self._build_infosets()

    @property
    def infosets_by_player(self) -> Dict[int, List[Infoset]]:
        return self._infosets_by_player

    def _build_infosets(self) -> None:
        grouped: Dict[Tuple[int, str], Infoset] = {}
        parent_map: Dict[str, set[int]] = {}
        for node in self.nodes.values():
            if node.player in (0, 1):
                key = (node.player, node.infoset)
                if key not in grouped:
                    grouped[key] = Infoset(node.infoset or f"I{node.node_id}", node.player, tuple(node.actions), depth=node.depth)
                info = grouped[key]
                if tuple(node.actions) != info.action_names:
                    raise ValueError(f"Infoset {info.infoset_id} has inconsistent actions")
                info.node_ids.append(node.node_id)
            for child_id in node.children.values():
                child = self.nodes[child_id]
                if child.player in (0, 1):
                    parent_map.setdefault(child.infoset or f"I{child.node_id}", set()).add(node.node_id)
        for info in grouped.values():
            info.parent_ids = sorted(parent_map.get(info.infoset_id, set()))
            self._infoset_lookup[info.infoset_id] = info
            self._infosets_by_player[info.player].append(info)
        for p in (0, 1):
            self._infosets_by_player[p].sort(key=lambda item: (item.depth, item.infoset_id))

    def initial_strategies(self) -> Dict[int, Dict[str, List[float]]]:
        result = {0: {}, 1: {}}
        for player, infosets in self._infosets_by_player.items():
            for info in infosets:
                n = len(info.action_names)
                result[player][info.infoset_id] = [1.0 / n] * n
        return result

    def expected_payoff(self, strategies: Dict[int, Dict[str, List[float]]]) -> float:
        def rec(node_id: int) -> float:
            node = self.nodes[node_id]
            if node.player == -1:
                return float(node.payoff)
            if node.player == -2:
                return sum(node.chance_probs[a] * rec(node.children[a]) for a in node.actions)
            probs = strategies[node.player][node.infoset]
            return sum(probs[idx] * rec(node.children[action]) for idx, action in enumerate(node.actions))
        return rec(self.root_id)

    def _traversal_data(self, strategies):
        player_reach = {0: {self.root_id: 1.0}, 1: {self.root_id: 1.0}}
        chance_reach = {self.root_id: 1.0}
        action_values: Dict[int, List[float]] = {}

        def rec(node_id: int, r0: float, r1: float, rc: float) -> float:
            player_reach[0][node_id] = r0
            player_reach[1][node_id] = r1
            chance_reach[node_id] = rc
            node = self.nodes[node_id]
            if node.player == -1:
                return float(node.payoff)
            if node.player == -2:
                values = []
                total = 0.0
                for action in node.actions:
                    prob = node.chance_probs[action]
                    value = rec(node.children[action], r0, r1, rc * prob)
                    values.append(value)
                    total += prob * value
                action_values[node_id] = values
                return total
            probs = strategies[node.player][node.infoset]
            values = []
            total = 0.0
            for idx, action in enumerate(node.actions):
                if node.player == 0:
                    value = rec(node.children[action], r0 * probs[idx], r1, rc)
                else:
                    value = rec(node.children[action], r0, r1 * probs[idx], rc)
                values.append(value)
                total += probs[idx] * value
            action_values[node_id] = values
            return total

        rec(self.root_id, 1.0, 1.0, 1.0)
        cf = {
            0: {nid: player_reach[1][nid] * chance_reach[nid] for nid in self.nodes},
            1: {nid: player_reach[0][nid] * chance_reach[nid] for nid in self.nodes},
        }
        return cf, action_values

    def local_gradients(self, player: int, strategies) -> Dict[str, List[float]]:
        cf, action_values = self._traversal_data(strategies)
        gradients: Dict[str, List[float]] = {}
        for info in self._infosets_by_player[player]:
            total = [0.0] * len(info.action_names)
            weight = 0.0
            for node_id in info.node_ids:
                reach = cf[player][node_id]
                if reach <= 0:
                    continue
                values = list(action_values[node_id])
                if player == 1:
                    values = [-v for v in values]
                total = [acc + reach * val for acc, val in zip(total, values)]
                weight += reach
            gradients[info.infoset_id] = [val / weight if weight > 0 else 0.0 for val in total]
        return gradients

    def infoset_reach(self, player: int, strategies) -> Dict[str, float]:
        cf, _ = self._traversal_data(strategies)
        return {info.infoset_id: sum(cf[player][node_id] for node_id in info.node_ids) for info in self._infosets_by_player[player]}

    def _br(self, node_id: int, player: int, strategies, memo: Dict[str, float]) -> float:
        node = self.nodes[node_id]
        if node.player == -1:
            return float(node.payoff if player == 0 else -node.payoff)
        if node.player == -2:
            return sum(node.chance_probs[a] * self._br(node.children[a], player, strategies, memo) for a in node.actions)
        if node.player != player:
            probs = strategies[node.player][node.infoset]
            return sum(probs[idx] * self._br(node.children[a], player, strategies, memo) for idx, a in enumerate(node.actions))
        key = f"{player}:{node.infoset}"
        if key in memo:
            return memo[key]
        info = self._infoset_lookup[node.infoset]
        best = -math.inf
        for action in info.action_names:
            total = 0.0
            for member_id in info.node_ids:
                total += self._br(self.nodes[member_id].children[action], player, strategies, memo)
            best = max(best, total / max(1, len(info.node_ids)))
        memo[key] = best
        return best

    def best_response_value(self, player: int, strategies) -> float:
        return self._br(self.root_id, player, strategies, {})

    def exploitability(self, strategies) -> float:
        ev0 = self.expected_payoff(strategies)
        br0 = self.best_response_value(0, strategies)
        br1 = self.best_response_value(1, strategies)
        return max(0.0, 0.5 * ((br0 - ev0) + (br1 + ev0)))


def build_matching_pennies() -> Game:
    nodes = {
        0: Node(0, 0, infoset='P0', actions=('H', 'T'), children={'H': 1, 'T': 2}, depth=0),
        1: Node(1, 1, infoset='P1', actions=('H', 'T'), children={'H': 3, 'T': 4}, depth=1),
        2: Node(2, 1, infoset='P1', actions=('H', 'T'), children={'H': 5, 'T': 6}, depth=1),
        3: Node(3, -1, payoff=1.0, depth=2),
        4: Node(4, -1, payoff=-1.0, depth=2),
        5: Node(5, -1, payoff=-1.0, depth=2),
        6: Node(6, -1, payoff=1.0, depth=2),
    }
    return Game(nodes)


class RandomEFGFactory:
    def __init__(self, max_depth: int, chance_branching: int, player_branching: int, infoset_merge_prob: float, payoff_scale: float, seed: int):
        self.max_depth = max_depth
        self.chance_branching = chance_branching
        self.player_branching = player_branching
        self.infoset_merge_prob = infoset_merge_prob
        self.payoff_scale = payoff_scale
        self.rng = random.Random(seed)
        self._next_node_id = 0
        self._infoset_pools: Dict[Tuple[int, int, Tuple[str, ...]], List[str]] = {}

    def build(self) -> Game:
        nodes: Dict[int, Node] = {}

        def new_node(depth: int) -> int:
            node_id = self._next_node_id
            self._next_node_id += 1
            if depth >= self.max_depth or (depth > 0 and self.rng.random() < 0.15):
                nodes[node_id] = Node(node_id, -1, payoff=self.rng.uniform(-self.payoff_scale, self.payoff_scale), depth=depth)
                return node_id
            if depth % 3 == 2:
                actions = tuple(f"c{i}" for i in range(self.chance_branching))
                raw = [self.rng.random() + 0.05 for _ in actions]
                total = sum(raw)
                probs = {a: p / total for a, p in zip(actions, raw)}
                node = Node(node_id, -2, actions=actions, chance_probs=probs, depth=depth)
                nodes[node_id] = node
                for action in actions:
                    node.children[action] = new_node(depth + 1)
                return node_id
            player = depth % 2
            actions = tuple(f"a{i}" for i in range(self.player_branching))
            pool_key = (player, depth, actions)
            pool = self._infoset_pools.setdefault(pool_key, [])
            if pool and self.rng.random() < self.infoset_merge_prob:
                infoset = self.rng.choice(pool)
            else:
                infoset = f"P{player}_D{depth}_{len(pool)}"
                pool.append(infoset)
            node = Node(node_id, player, infoset=infoset, actions=actions, depth=depth)
            nodes[node_id] = node
            for action in actions:
                node.children[action] = new_node(depth + 1)
            return node_id

        return Game(nodes, new_node(0))
