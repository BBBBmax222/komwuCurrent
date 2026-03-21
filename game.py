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


@dataclass
class TreeplexInfoset:
    infoset_id: str
    parent_sequence_id: int
    start_sequence_id: int
    end_sequence_id: int
    depth: int


class Treeplex:
    def __init__(self, infosets: List[TreeplexInfoset], children: List[List[TreeplexInfoset]], n_sequences: int):
        self.infosets = sorted(infosets, key=lambda info: (-info.depth, info.infoset_id))
        self.children = children
        self.n_sequences = n_sequences
        self.n_infosets = len(infosets)

    def is_sf_strategy(self, x: List[float], tol: float = 1e-7) -> bool:
        if len(x) != self.n_sequences:
            return False
        if abs(x[0] - 1.0) > tol:
            return False
        for info in self.infosets:
            total = sum(x[seq] for seq in range(info.start_sequence_id, info.end_sequence_id + 1))
            if abs(total - x[info.parent_sequence_id]) > tol:
                return False
            for seq in range(info.start_sequence_id, info.end_sequence_id + 1):
                if x[seq] < -tol:
                    return False
        return True

    def best_response_value(self, gradient: List[float]) -> float:
        info_values: Dict[str, float] = {}
        for info in self.infosets:
            best = -math.inf
            for seq in range(info.start_sequence_id, info.end_sequence_id + 1):
                child_sum = sum(info_values[child.infoset_id] for child in self.children[seq])
                best = max(best, gradient[seq] + child_sum)
            info_values[info.infoset_id] = best
        return gradient[0] + sum(info_values[child.infoset_id] for child in self.children[0])

    def behavioral_from_sequence(self, x: List[float]) -> Dict[str, List[float]]:
        behavior: Dict[str, List[float]] = {}
        for info in self.infosets:
            parent = x[info.parent_sequence_id]
            if parent <= 1e-15:
                n = info.end_sequence_id - info.start_sequence_id + 1
                behavior[info.infoset_id] = [1.0 / n] * n
            else:
                behavior[info.infoset_id] = [
                    x[seq] / parent for seq in range(info.start_sequence_id, info.end_sequence_id + 1)
                ]
        return behavior


class Game:
    def __init__(self, nodes: Dict[int, Node], root_id: int = 0):
        self.nodes = nodes
        self.root_id = root_id
        self.n_players = 2
        self._infosets_by_player: Dict[int, List[Infoset]] = {0: [], 1: []}
        self._infoset_lookup: Dict[str, Infoset] = {}
        self._build_infosets()
        self.tpxs = {0: self._build_treeplex(0), 1: self._build_treeplex(1)}
        self.payoff_matrix = self._build_payoff_matrix()

    @property
    def infosets_by_player(self) -> Dict[int, List[Infoset]]:
        return self._infosets_by_player

    def _build_infosets(self) -> None:
        grouped: Dict[Tuple[int, str], Infoset] = {}
        for node in self.nodes.values():
            if node.player in (0, 1):
                key = (node.player, node.infoset)
                if key not in grouped:
                    grouped[key] = Infoset(node.infoset or f"I{node.node_id}", node.player, tuple(node.actions), depth=node.depth)
                info = grouped[key]
                if tuple(node.actions) != info.action_names:
                    raise ValueError(f"Infoset {info.infoset_id} has inconsistent actions")
                info.node_ids.append(node.node_id)
        for info in grouped.values():
            self._infoset_lookup[info.infoset_id] = info
            self._infosets_by_player[info.player].append(info)
        for p in (0, 1):
            self._infosets_by_player[p].sort(key=lambda item: (item.depth, item.infoset_id))

    def _build_treeplex(self, player: int) -> Treeplex:
        next_seq = 1
        seq_map: Dict[str, Dict[str, int]] = {}
        infosets: List[TreeplexInfoset] = []
        parent_map: Dict[str, int] = {}

        def dfs(node_id: int, last_seq: int) -> None:
            nonlocal next_seq
            node = self.nodes[node_id]
            if node.player == -1:
                return
            if node.player == player:
                info_id = node.infoset or f"I{node.node_id}"
                if info_id not in seq_map:
                    start = next_seq
                    action_to_seq = {}
                    for action in node.actions:
                        action_to_seq[action] = next_seq
                        next_seq += 1
                    seq_map[info_id] = action_to_seq
                    parent_map[info_id] = last_seq
                    infosets.append(TreeplexInfoset(info_id, last_seq, start, next_seq - 1, node.depth))
                elif parent_map[info_id] != last_seq:
                    raise ValueError(f"Infoset {info_id} violates perfect recall / treeplex parent consistency")
                for action in node.actions:
                    dfs(node.children[action], seq_map[info_id][action])
                return
            for action in node.actions:
                dfs(node.children[action], last_seq)

        dfs(self.root_id, 0)
        children: List[List[TreeplexInfoset]] = [[] for _ in range(next_seq)]
        for info in infosets:
            children[info.parent_sequence_id].append(info)
        return Treeplex(infosets, children, next_seq)

    def _build_payoff_matrix(self) -> List[List[float]]:
        rows = self.tpxs[0].n_sequences
        cols = self.tpxs[1].n_sequences
        matrix = [[0.0 for _ in range(cols)] for _ in range(rows)]

        seq_lookup: Dict[int, Dict[str, Dict[str, int]]] = {0: {}, 1: {}}
        for player in (0, 1):
            for info in self.tpxs[player].infosets:
                base = self._infoset_lookup[info.infoset_id]
                seq_lookup[player][info.infoset_id] = {
                    action: info.start_sequence_id + idx for idx, action in enumerate(base.action_names)
                }

        def dfs(node_id: int, chance_reach: float, last0: int, last1: int) -> None:
            node = self.nodes[node_id]
            if node.player == -1:
                matrix[last0][last1] += chance_reach * node.payoff
                return
            if node.player == -2:
                for action in node.actions:
                    dfs(node.children[action], chance_reach * node.chance_probs[action], last0, last1)
                return
            if node.player == 0:
                for action in node.actions:
                    dfs(node.children[action], chance_reach, seq_lookup[0][node.infoset][action], last1)
            else:
                for action in node.actions:
                    dfs(node.children[action], chance_reach, last0, seq_lookup[1][node.infoset][action])

        dfs(self.root_id, 1.0, 0, 0)
        return matrix

    def initial_strategies(self) -> Dict[int, List[float]]:
        strategies = {}
        for player in (0, 1):
            x = [0.0] * self.tpxs[player].n_sequences
            x[0] = 1.0
            for info in reversed(self.tpxs[player].infosets):
                parent = x[info.parent_sequence_id]
                n = info.end_sequence_id - info.start_sequence_id + 1
                for seq in range(info.start_sequence_id, info.end_sequence_id + 1):
                    x[seq] = parent / n
            strategies[player] = x
        return strategies

    def utility_gradient(self, player: int, strategies: Dict[int, List[float]]) -> List[float]:
        if player == 0:
            opp = strategies[1]
            return [sum(self.payoff_matrix[row][col] * opp[col] for col in range(len(opp))) for row in range(len(self.payoff_matrix))]
        me = strategies[0]
        cols = len(self.payoff_matrix[0])
        return [
            -sum(me[row] * self.payoff_matrix[row][col] for row in range(len(me)))
            for col in range(cols)
        ]

    def expected_payoff(self, strategies: Dict[int, List[float]]) -> float:
        x0, x1 = strategies[0], strategies[1]
        total = 0.0
        for i in range(len(x0)):
            if x0[i] == 0.0:
                continue
            total += x0[i] * sum(self.payoff_matrix[i][j] * x1[j] for j in range(len(x1)))
        return total

    def exploitability(self, strategies: Dict[int, List[float]]) -> float:
        g0 = self.utility_gradient(0, strategies)
        g1 = self.utility_gradient(1, strategies)
        ev0 = sum(g0[i] * strategies[0][i] for i in range(len(g0)))
        ev1 = sum(g1[i] * strategies[1][i] for i in range(len(g1)))
        br0 = self.tpxs[0].best_response_value(g0)
        br1 = self.tpxs[1].best_response_value(g1)
        return max(0.0, 0.5 * ((br0 - ev0) + (br1 - ev1)))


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
        self._next_infoset_id = 0
        self._infoset_pools: Dict[Tuple[int, int, Tuple[str, ...], Tuple[str, ...]], List[str]] = {}

    def build(self) -> Game:
        nodes: Dict[int, Node] = {}

        def new_node(depth: int, own_histories: Tuple[Tuple[str, ...], Tuple[str, ...]]) -> int:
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
                    node.children[action] = new_node(depth + 1, own_histories)
                return node_id
            player = depth % 2
            actions = tuple(f"a{i}" for i in range(self.player_branching))
            pool_key = (player, depth, actions, own_histories[player])
            pool = self._infoset_pools.setdefault(pool_key, [])
            # For the faithful treeplex backbone we keep the generated games perfect-recall
            # compatible. We therefore only use unique infosets here instead of behavioral-only
            # merging that can violate sequence-form parent consistency.
            infoset = f"P{player}_D{depth}_{self._next_infoset_id}"
            self._next_infoset_id += 1
            pool.append(infoset)
            node = Node(node_id, player, infoset=infoset, actions=actions, depth=depth)
            nodes[node_id] = node
            for action in actions:
                next_histories = list(own_histories)
                next_histories[player] = own_histories[player] + (action,)
                node.children[action] = new_node(depth + 1, (tuple(next_histories[0]), tuple(next_histories[1])))
            return node_id

        return Game(nodes, new_node(0, ((), ())))
