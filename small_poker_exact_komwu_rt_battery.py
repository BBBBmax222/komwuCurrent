#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from dataclasses import dataclass, field
from itertools import combinations, product
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import matplotlib.pyplot as plt


# =========================
# Config defaults
# =========================
DEFAULT_GAME_SPECS = [
    ("kuhn", {"deck_size": 3}),
    ("gkuhn", {"deck_size": 4}),
    ("gkuhn", {"deck_size": 5}),
    ("gkuhn", {"deck_size": 6}),
    ("onecard", {"deck_size": 4}),
    ("onecard", {"deck_size": 6}),
    ("onecard", {"deck_size": 8}),
    ("mini_leduc", {"ranks": 3}),
]

DEFAULT_SEEDS = [0, 1, 2]
DEFAULT_SWEEP_ITERS = 250
DEFAULT_FINAL_ITERS = 1200
DEFAULT_THRESHOLD = 2e-2
DEFAULT_OUTDIR = "outputs/small_poker_exact_komwu_rt"
DEFAULT_SAVE_PLOTS = True
DEFAULT_SMOKE = False

ETA_GRID = {
    "KOMWU": [0.05, 0.1, 0.2],
    "KOMWU-EO": [0.05, 0.1, 0.2],
    "KOMWU-RT": [0.05, 0.1, 0.2],
    "KOMWU-EO-RT": [0.05, 0.1, 0.2],
}
EO_L_GRID = [2.5, 4.0, 6.0]
RT_TAU_GRID = [0.2, 0.5, 1.0]
RT_REFRESH_GRID = [1, 5]
RT_SCHEDULES = ["cosine", "linear", "exponential", "none"]


# =========================
# EFG representation
# =========================
@dataclass
class Node:
    node_id: int
    player: int  # -2 chance, -1 terminal, else {0,1}
    infoset: Optional[str] = None
    actions: Tuple[str, ...] = ()
    children: Dict[str, int] = field(default_factory=dict)
    chance_probs: Dict[str, float] = field(default_factory=dict)
    payoff_p0: float = 0.0
    depth: int = 0


@dataclass
class Infoset:
    infoset_id: str
    player: int
    action_names: Tuple[str, ...]
    node_ids: List[int] = field(default_factory=list)
    depth: int = 0


class Game:
    def __init__(self, nodes: Dict[int, Node], root: int, name: str):
        self.nodes = nodes
        self.root = root
        self.name = name
        self.infosets_by_player: Dict[int, List[Infoset]] = {0: [], 1: []}
        self.infoset_lookup: Dict[str, Infoset] = {}
        self._build_infosets()

    def _build_infosets(self) -> None:
        grouped: Dict[Tuple[int, str], Infoset] = {}
        for n in self.nodes.values():
            if n.player in (0, 1):
                key = (n.player, n.infoset)
                if key not in grouped:
                    grouped[key] = Infoset(n.infoset, n.player, tuple(n.actions), [], n.depth)
                info = grouped[key]
                if tuple(n.actions) != info.action_names:
                    raise ValueError(f"Inconsistent actions in infoset {n.infoset}")
                info.node_ids.append(n.node_id)
                info.depth = min(info.depth, n.depth)
        for info in grouped.values():
            self.infoset_lookup[info.infoset_id] = info
            self.infosets_by_player[info.player].append(info)
        for p in (0, 1):
            self.infosets_by_player[p].sort(key=lambda x: (x.depth, x.infoset_id))

    def uniform_profile(self) -> Dict[int, Dict[str, np.ndarray]]:
        prof: Dict[int, Dict[str, np.ndarray]] = {0: {}, 1: {}}
        for p in (0, 1):
            for info in self.infosets_by_player[p]:
                n = len(info.action_names)
                prof[p][info.infoset_id] = np.full(n, 1.0 / n, dtype=np.float32)
        return prof

    def _traverse_values(self, profile: Dict[int, Dict[str, np.ndarray]]):
        v_cache: Dict[int, float] = {}
        r0: Dict[int, float] = {self.root: 1.0}
        r1: Dict[int, float] = {self.root: 1.0}
        rc: Dict[int, float] = {self.root: 1.0}
        action_values: Dict[int, np.ndarray] = {}

        def rec(nid: int, rp0: float, rp1: float, rcp: float) -> float:
            r0[nid] = rp0
            r1[nid] = rp1
            rc[nid] = rcp
            n = self.nodes[nid]
            if n.player == -1:
                v_cache[nid] = float(n.payoff_p0)
                return v_cache[nid]
            if n.player == -2:
                vals = []
                tot = 0.0
                for a in n.actions:
                    pr = n.chance_probs[a]
                    child = n.children[a]
                    vc = rec(child, rp0, rp1, rcp * pr)
                    vals.append(vc)
                    tot += pr * vc
                action_values[nid] = np.array(vals, dtype=np.float64)
                v_cache[nid] = tot
                return tot
            probs = profile[n.player][n.infoset]
            vals = []
            tot = 0.0
            for i, a in enumerate(n.actions):
                child = n.children[a]
                if n.player == 0:
                    vc = rec(child, rp0 * float(probs[i]), rp1, rcp)
                else:
                    vc = rec(child, rp0, rp1 * float(probs[i]), rcp)
                vals.append(vc)
                tot += float(probs[i]) * vc
            action_values[nid] = np.array(vals, dtype=np.float64)
            v_cache[nid] = tot
            return tot

        ev = rec(self.root, 1.0, 1.0, 1.0)
        cf = {
            0: {nid: r1[nid] * rc[nid] for nid in self.nodes},
            1: {nid: r0[nid] * rc[nid] for nid in self.nodes},
        }
        return ev, cf, action_values

    def local_gradients(self, player: int, profile: Dict[int, Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        _, cf, action_vals = self._traverse_values(profile)
        out: Dict[str, np.ndarray] = {}
        for info in self.infosets_by_player[player]:
            accum = np.zeros(len(info.action_names), dtype=np.float64)
            w = 0.0
            for nid in info.node_ids:
                reach = cf[player][nid]
                if reach <= 0:
                    continue
                vals = action_vals[nid].copy()
                if player == 1:
                    vals = -vals
                accum += reach * vals
                w += reach
            out[info.infoset_id] = (accum / w if w > 0 else accum).astype(np.float32)
        return out

    def infoset_reach(self, player: int, profile: Dict[int, Dict[str, np.ndarray]]) -> Dict[str, float]:
        _, cf, _ = self._traverse_values(profile)
        return {
            info.infoset_id: float(sum(cf[player][nid] for nid in info.node_ids))
            for info in self.infosets_by_player[player]
        }

    def expected_payoff(self, profile: Dict[int, Dict[str, np.ndarray]]) -> float:
        ev, _, _ = self._traverse_values(profile)
        return float(ev)

    def best_response_value(self, br_player: int, profile: Dict[int, Dict[str, np.ndarray]]) -> float:
        # Exact tabular best response over infosets using counterfactual reach weights.
        cf_weight: Dict[int, float] = {self.root: 1.0}

        def fw(nid: int):
            n = self.nodes[nid]
            if n.player == -1:
                return
            if n.player == -2:
                for a in n.actions:
                    c = n.children[a]
                    cf_weight[c] = cf_weight[nid] * n.chance_probs[a]
                    fw(c)
            elif n.player == br_player:
                for a in n.actions:
                    c = n.children[a]
                    cf_weight[c] = cf_weight[nid]
                    fw(c)
            else:
                sigma = profile[n.player][n.infoset]
                for i, a in enumerate(n.actions):
                    c = n.children[a]
                    cf_weight[c] = cf_weight[nid] * float(sigma[i])
                    fw(c)

        fw(self.root)

        value: Dict[int, float] = {}
        br_action: Dict[str, int] = {}
        max_depth = max(n.depth for n in self.nodes.values())

        for d in range(max_depth, -1, -1):
            for n in self.nodes.values():
                if n.depth != d:
                    continue
                if n.player == -1:
                    value[n.node_id] = n.payoff_p0 if br_player == 0 else -n.payoff_p0
                elif n.player == -2:
                    value[n.node_id] = sum(n.chance_probs[a] * value[n.children[a]] for a in n.actions)
                elif n.player != br_player:
                    sigma = profile[n.player][n.infoset]
                    value[n.node_id] = sum(float(sigma[i]) * value[n.children[a]] for i, a in enumerate(n.actions))

            for info in self.infosets_by_player[br_player]:
                if info.depth != d or info.infoset_id in br_action:
                    continue
                q = np.zeros(len(info.action_names), dtype=np.float64)
                for nid in info.node_ids:
                    n = self.nodes[nid]
                    w = cf_weight.get(nid, 0.0)
                    if w == 0.0:
                        continue
                    for i, a in enumerate(info.action_names):
                        q[i] += w * value[n.children[a]]
                br_action[info.infoset_id] = int(np.argmax(q))

            for n in self.nodes.values():
                if n.depth == d and n.player == br_player:
                    i = br_action[n.infoset]
                    value[n.node_id] = value[n.children[n.actions[i]]]

        return float(value[self.root])

    def exploitability(self, profile: Dict[int, Dict[str, np.ndarray]]) -> float:
        ev = self.expected_payoff(profile)
        br0 = self.best_response_value(0, profile)
        br1 = self.best_response_value(1, profile)
        return max(0.0, 0.5 * ((br0 - ev) + (br1 + ev)))


class GameBuilder:
    def __init__(self):
        self.nodes: Dict[int, Node] = {}
        self._next = 0

    def add_node(self, player: int, infoset: Optional[str], actions: Tuple[str, ...], depth: int) -> int:
        nid = self._next
        self._next += 1
        self.nodes[nid] = Node(nid, player, infoset=infoset, actions=actions, depth=depth)
        return nid

    def add_terminal(self, payoff_p0: float, depth: int) -> int:
        nid = self._next
        self._next += 1
        self.nodes[nid] = Node(nid, -1, payoff_p0=payoff_p0, depth=depth)
        return nid


def showdown_strength_onecard(card: int) -> Tuple[int, int]:
    return (0, card)


def showdown_strength_leduc(private_card: int, board: int, rank_count: int) -> Tuple[int, int]:
    pr = private_card % rank_count
    br = board % rank_count
    if pr == br:
        return (1, pr)
    return (0, pr)


def compare_strength(s0: Tuple[int, int], s1: Tuple[int, int]) -> int:
    if s0 > s1:
        return 1
    if s1 > s0:
        return -1
    return 0


def terminal_payoff(stack0: int, stack1: int, winner: int) -> float:
    if winner == 0:
        return float(stack1)
    if winner == 1:
        return -float(stack0)
    return 0.0


def build_kuhn_like(deck: List[int], name: str, onecard_ties: bool = False) -> Game:
    gb = GameBuilder()

    # chance root over ordered deals without replacement
    root = gb.add_node(-2, None, tuple(), 0)
    deals = [(c0, c1) for c0 in deck for c1 in deck if c1 != c0]
    actions = tuple(f"d{i}" for i in range(len(deals)))
    gb.nodes[root].actions = actions
    prob = 1.0 / len(actions)
    gb.nodes[root].chance_probs = {a: prob for a in actions}

    def rec_turn(card0: int, card1: int, hist: str, to_move: int, stack0: int, stack1: int, depth: int) -> int:
        if hist in ("cc", "bc", "cbc"):
            if onecard_ties:
                cmp = compare_strength(showdown_strength_onecard(card0), showdown_strength_onecard(card1))
            else:
                cmp = 1 if card0 > card1 else -1
            winner = 0 if cmp > 0 else (1 if cmp < 0 else -1)
            return gb.add_terminal(terminal_payoff(stack0, stack1, winner), depth)
        if hist in ("bf", "cbf"):
            winner = 0 if hist == "bf" else 1
            return gb.add_terminal(terminal_payoff(stack0, stack1, winner), depth)

        if hist == "":
            actions_local = ("c", "b")
        elif hist == "c":
            actions_local = ("c", "b")
        elif hist == "b":
            actions_local = ("f", "c")
        elif hist == "cb":
            actions_local = ("f", "c")
        else:
            raise ValueError(hist)

        info_card = card0 if to_move == 0 else card1
        infoset = f"P{to_move}|C{info_card}|H{hist}"
        nid = gb.add_node(to_move, infoset, actions_local, depth)
        for a in actions_local:
            nh = hist + a
            ns0, ns1 = stack0, stack1
            if a == "b":
                if to_move == 0:
                    ns0 += 1
                else:
                    ns1 += 1
            if a == "c" and hist in ("b", "cb"):
                if to_move == 0:
                    ns0 += 1
                else:
                    ns1 += 1
            child = rec_turn(card0, card1, nh, 1 - to_move, ns0, ns1, depth + 1)
            gb.nodes[nid].children[a] = child
        return nid

    for i, (c0, c1) in enumerate(deals):
        child = rec_turn(c0, c1, "", 0, 1, 1, 1)
        gb.nodes[root].children[f"d{i}"] = child

    return Game(gb.nodes, root, name)


def build_mini_leduc(ranks: int = 3) -> Game:
    # Deck has two copies per rank.
    deck = [r for r in range(ranks) for _ in (0, 1)]
    gb = GameBuilder()
    root = gb.add_node(-2, None, tuple(), 0)

    # ordered private deals without replacement (index-level cards)
    card_ids = list(range(len(deck)))
    priv_deals = [(i, j) for i in card_ids for j in card_ids if j != i]
    actions = tuple(f"pd{k}" for k in range(len(priv_deals)))
    gb.nodes[root].actions = actions
    gb.nodes[root].chance_probs = {a: 1.0 / len(actions) for a in actions}

    def rec_round(card0_id: int, card1_id: int, board_id: Optional[int], round_idx: int, hist: str,
                  to_move: int, stack0: int, stack1: int, depth: int) -> int:
        # end round patterns: cc / bc / cbc continue; bf / cbf fold
        if hist in ("bf", "cbf"):
            winner = 0 if hist == "bf" else 1
            return gb.add_terminal(terminal_payoff(stack0, stack1, winner), depth)
        if hist in ("cc", "bc", "cbc"):
            if round_idx == 0:
                remaining = [cid for cid in card_ids if cid not in (card0_id, card1_id)]
                nid = gb.add_node(-2, None, tuple(f"bd{i}" for i in range(len(remaining))), depth)
                p = 1.0 / len(remaining)
                gb.nodes[nid].chance_probs = {a: p for a in gb.nodes[nid].actions}
                for i, cid in enumerate(remaining):
                    nxt = rec_round(card0_id, card1_id, cid, 1, "", 0, stack0, stack1, depth + 1)
                    gb.nodes[nid].children[f"bd{i}"] = nxt
                return nid
            # showdown after round 2
            c0 = deck[card0_id]
            c1 = deck[card1_id]
            b = deck[board_id] if board_id is not None else -1
            s0 = showdown_strength_leduc(c0, b, ranks)
            s1 = showdown_strength_leduc(c1, b, ranks)
            cmp = compare_strength(s0, s1)
            winner = 0 if cmp > 0 else (1 if cmp < 0 else -1)
            return gb.add_terminal(terminal_payoff(stack0, stack1, winner), depth)

        if hist == "":
            acts = ("c", "b")
        elif hist == "c":
            acts = ("c", "b")
        elif hist in ("b", "cb"):
            acts = ("f", "c")
        else:
            raise ValueError(hist)

        c0 = deck[card0_id]
        c1 = deck[card1_id]
        private = c0 if to_move == 0 else c1
        board_rank = "N" if board_id is None else str(deck[board_id])
        infoset = f"P{to_move}|R{round_idx}|C{private}|B{board_rank}|H{hist}"
        nid = gb.add_node(to_move, infoset, acts, depth)
        bet_size = 1 if round_idx == 0 else 2
        for a in acts:
            ns0, ns1 = stack0, stack1
            if a == "b":
                if to_move == 0:
                    ns0 += bet_size
                else:
                    ns1 += bet_size
            if a == "c" and hist in ("b", "cb"):
                if to_move == 0:
                    ns0 += bet_size
                else:
                    ns1 += bet_size
            nh = hist + a
            nxt = rec_round(card0_id, card1_id, board_id, round_idx, nh, 1 - to_move, ns0, ns1, depth + 1)
            gb.nodes[nid].children[a] = nxt
        return nid

    for k, (i, j) in enumerate(priv_deals):
        gb.nodes[root].children[f"pd{k}"] = rec_round(i, j, None, 0, "", 0, 1, 1, 1)

    return Game(gb.nodes, root, f"mini_leduc_r{ranks}")


# =========================
# Exact KOMWU family (behavioral form used in local repo)
# =========================
def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return (e / np.sum(e)).astype(np.float32)


@dataclass
class RTConfig:
    tau: float = 0.0
    schedule: str = "cosine"  # none, linear, cosine, exponential
    refresh: int = 1
    ref_mix: float = 1.0
    log_eps: float = 1e-12

    def tau_at(self, t: int, horizon: int) -> float:
        if self.tau <= 0.0:
            return 0.0
        if self.schedule == "none":
            return self.tau
        frac = min(1.0, max(0.0, t / max(1, horizon)))
        if self.schedule == "linear":
            return self.tau * (1.0 - frac)
        if self.schedule == "cosine":
            return self.tau * 0.5 * (1.0 + math.cos(math.pi * frac))
        if self.schedule == "exponential":
            return self.tau * math.exp(-6.0 * frac)
        raise ValueError(f"Unknown schedule: {self.schedule}")


class KOMWUAgent:
    """
    Baseline KOMWU and exact EO/RT variants built as direct modifications.

    KOMWU: x <- x + eta * (g + lambda*(g-g_prev)), lambda=0 baseline.
    EO: same with configurable lambda=L (>2 typical).
    RT: add tau_t * (log pi - log ref_pi) reward transform term.
    EO-RT: combine both exactly in same update expression.
    """

    def __init__(self, game: Game, player: int, eta: float, eo_L: float = 0.0, rt: Optional[RTConfig] = None):
        self.game = game
        self.player = player
        self.eta = float(eta)
        self.eo_L = float(eo_L)
        self.rt = rt or RTConfig(tau=0.0, schedule="none", refresh=1)
        self.infosets = game.infosets_by_player[player]

        self.logits: Dict[str, np.ndarray] = {}
        self.policy: Dict[str, np.ndarray] = {}
        self.reference_policy: Dict[str, np.ndarray] = {}
        self.last_grad_eff: Dict[str, np.ndarray] = {}
        for info in self.infosets:
            n = len(info.action_names)
            z = np.zeros(n, dtype=np.float32)
            p = np.full(n, 1.0 / n, dtype=np.float32)
            self.logits[info.infoset_id] = z
            self.policy[info.infoset_id] = p
            self.reference_policy[info.infoset_id] = p.copy()
            self.last_grad_eff[info.infoset_id] = np.zeros(n, dtype=np.float32)

    def current_policy(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.policy.items()}

    def _maybe_refresh_reference(self, t: int) -> None:
        r = self.rt.refresh
        if r <= 0:
            return
        if t % r != 0:
            return
        mix = float(self.rt.ref_mix)
        for k in self.policy:
            rp = self.reference_policy[k]
            cp = self.policy[k]
            self.reference_policy[k] = ((1.0 - mix) * rp + mix * cp).astype(np.float32)
            self.reference_policy[k] /= np.sum(self.reference_policy[k])

    def observe(self, raw_grad: Dict[str, np.ndarray], t: int, horizon: int) -> Dict[str, float]:
        self._maybe_refresh_reference(t)
        tau_t = float(self.rt.tau_at(t, horizon))
        raw_n2 = 0.0
        bonus_n2 = 0.0
        for info in self.infosets:
            k = info.infoset_id
            g = raw_grad[k].astype(np.float32)
            rt_bonus = np.zeros_like(g)
            if tau_t > 0.0:
                pi = np.clip(self.policy[k], self.rt.log_eps, 1.0)
                pref = np.clip(self.reference_policy[k], self.rt.log_eps, 1.0)
                rt_bonus = tau_t * (np.log(pi) - np.log(pref))
            g_eff = g + rt_bonus
            g_optim = g_eff + self.eo_L * (g_eff - self.last_grad_eff[k])
            self.logits[k] = (self.logits[k] + self.eta * g_optim).astype(np.float32)
            self.policy[k] = softmax(self.logits[k])
            self.last_grad_eff[k] = g_eff
            raw_n2 += float(np.dot(g, g))
            bonus_n2 += float(np.dot(rt_bonus, rt_bonus))
        return {
            "raw_gradient_norm": math.sqrt(raw_n2),
            "rt_bonus_norm": math.sqrt(bonus_n2),
            "tau": tau_t,
        }


# =========================
# Experiment logic
# =========================
@dataclass
class FamilyCfg:
    family: str
    eta: float
    L: float = 0.0
    tau: float = 0.0
    refresh: int = 1
    schedule: str = "cosine"


def make_agents(game: Game, cfg: FamilyCfg) -> Dict[int, KOMWUAgent]:
    if cfg.family == "KOMWU":
        rt = RTConfig(tau=0.0, schedule="none", refresh=1)
        return {0: KOMWUAgent(game, 0, cfg.eta, eo_L=0.0, rt=rt), 1: KOMWUAgent(game, 1, cfg.eta, eo_L=0.0, rt=rt)}
    if cfg.family == "KOMWU-EO":
        rt = RTConfig(tau=0.0, schedule="none", refresh=1)
        return {0: KOMWUAgent(game, 0, cfg.eta, eo_L=cfg.L, rt=rt), 1: KOMWUAgent(game, 1, cfg.eta, eo_L=cfg.L, rt=rt)}
    if cfg.family == "KOMWU-RT":
        rt = RTConfig(tau=cfg.tau, schedule=cfg.schedule, refresh=cfg.refresh)
        return {0: KOMWUAgent(game, 0, cfg.eta, eo_L=0.0, rt=rt), 1: KOMWUAgent(game, 1, cfg.eta, eo_L=0.0, rt=rt)}
    if cfg.family == "KOMWU-EO-RT":
        rt = RTConfig(tau=cfg.tau, schedule=cfg.schedule, refresh=cfg.refresh)
        return {0: KOMWUAgent(game, 0, cfg.eta, eo_L=cfg.L, rt=rt), 1: KOMWUAgent(game, 1, cfg.eta, eo_L=cfg.L, rt=rt)}
    raise ValueError(cfg.family)


def profile_from_agents(agents: Dict[int, KOMWUAgent]) -> Dict[int, Dict[str, np.ndarray]]:
    return {0: agents[0].current_policy(), 1: agents[1].current_policy()}


def run_config(game: Game, cfg: FamilyCfg, iterations: int, threshold: float, keep_curve: bool = True) -> Dict[str, Any]:
    agents = make_agents(game, cfg)
    gap_curve = np.empty(iterations, dtype=np.float32)
    best_curve = np.empty(iterations, dtype=np.float32)
    best = float("inf")
    best_iter = -1
    hit_iter = -1

    for t in range(1, iterations + 1):
        prof = profile_from_agents(agents)
        g0 = game.local_gradients(0, prof)
        g1 = game.local_gradients(1, prof)
        agents[0].observe(g0, t, iterations)
        agents[1].observe(g1, t, iterations)

        prof = profile_from_agents(agents)
        gap = float(game.exploitability(prof))
        gap_curve[t - 1] = gap
        if gap < best:
            best = gap
            best_iter = t
        best_curve[t - 1] = best
        if hit_iter < 0 and gap <= threshold:
            hit_iter = t

    return {
        "config": cfg,
        "final_gap": float(gap_curve[-1]),
        "best_gap": float(best),
        "best_iter": int(best_iter),
        "threshold_hit": int(hit_iter),
        "gap_curve": gap_curve if keep_curve else None,
        "best_curve": best_curve if keep_curve else None,
    }


def family_grid(family: str, smoke: bool) -> List[FamilyCfg]:
    if smoke:
        etas = ETA_GRID[family][:2]
        Ls = EO_L_GRID[:1]
        taus = RT_TAU_GRID[:1]
        refreshes = [1]
        schedules = ["cosine"]
    else:
        etas = ETA_GRID[family]
        Ls = EO_L_GRID
        taus = RT_TAU_GRID
        refreshes = RT_REFRESH_GRID
        schedules = RT_SCHEDULES

    if family == "KOMWU":
        return [FamilyCfg(family, eta=e) for e in etas]
    if family == "KOMWU-EO":
        return [FamilyCfg(family, eta=e, L=L) for e, L in product(etas, Ls)]
    if family == "KOMWU-RT":
        return [FamilyCfg(family, eta=e, tau=tau, refresh=r, schedule=s) for e, tau, r, s in product(etas, taus, refreshes, schedules)]
    if family == "KOMWU-EO-RT":
        return [FamilyCfg(family, eta=e, L=L, tau=tau, refresh=r, schedule=s) for e, L, tau, r, s in product(etas, Ls, taus, refreshes, schedules)]
    raise ValueError(family)


def choose_best(sweep_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    def key(r):
        hit = r["threshold_hit"] if r["threshold_hit"] > 0 else 10**9
        return (r["best_gap"], hit)
    return min(sweep_runs, key=key)


def build_games(specs: List[Tuple[str, Dict[str, int]]]) -> List[Game]:
    out = []
    for gname, kw in specs:
        if gname == "kuhn":
            n = kw["deck_size"]
            out.append(build_kuhn_like(list(range(n)), f"kuhn_{n}", onecard_ties=False))
        elif gname == "gkuhn":
            n = kw["deck_size"]
            out.append(build_kuhn_like(list(range(n)), f"gkuhn_{n}", onecard_ties=False))
        elif gname == "onecard":
            n = kw["deck_size"]
            deck = [r for r in range(n // 2) for _ in (0, 1)]
            out.append(build_kuhn_like(deck, f"onecard_{n}", onecard_ties=True))
        elif gname == "mini_leduc":
            out.append(build_mini_leduc(kw.get("ranks", 3)))
        else:
            raise ValueError(gname)
    return out


def plot_curves(per_game_best: Dict[str, Dict[str, Dict[str, Any]]], outdir: Path) -> None:
    families = ["KOMWU", "KOMWU-EO", "KOMWU-RT", "KOMWU-EO-RT"]
    for g, fmap in per_game_best.items():
        plt.figure(figsize=(8, 4.5))
        for fam in families:
            y = fmap[fam]["gap_curve"]
            plt.plot(np.arange(1, len(y) + 1), y, label=fam)
        plt.yscale("log")
        plt.xlabel("iteration")
        plt.ylabel("exploitability/gap")
        plt.title(f"{g}: selected run raw gap")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"{g}_selected_raw.png", dpi=140)
        plt.close()

        plt.figure(figsize=(8, 4.5))
        for fam in families:
            y = fmap[fam]["best_curve"]
            plt.plot(np.arange(1, len(y) + 1), y, label=fam)
        plt.yscale("log")
        plt.xlabel("iteration")
        plt.ylabel("best-so-far gap")
        plt.title(f"{g}: selected run best-so-far gap")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"{g}_selected_bestsofar.png", dpi=140)
        plt.close()


def aggregate_plots(all_runs: List[Dict[str, Any]], final_iters: int, outdir: Path) -> None:
    families = ["KOMWU", "KOMWU-EO", "KOMWU-RT", "KOMWU-EO-RT"]
    for typ in ("gap_curve", "best_curve"):
        for stat in ("mean", "median"):
            plt.figure(figsize=(8, 4.5))
            for fam in families:
                arr = np.array([r[typ] for r in all_runs if r["family"] == fam], dtype=np.float32)
                if len(arr) == 0:
                    continue
                y = arr.mean(axis=0) if stat == "mean" else np.median(arr, axis=0)
                plt.plot(np.arange(1, final_iters + 1), y, label=fam)
            plt.yscale("log")
            plt.xlabel("iteration")
            plt.ylabel("gap")
            plt.title(f"Aggregate {typ} {stat}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(outdir / f"aggregate_{typ}_{stat}.png", dpi=140)
            plt.close()


def dashboard(summary: Dict[str, Dict[str, Any]], outdir: Path) -> None:
    families = list(summary.keys())
    wins = [summary[f]["wins"] for f in families]
    avg_final = [summary[f]["avg_final"] for f in families]
    avg_best = [summary[f]["avg_best"] for f in families]

    x = np.arange(len(families))
    plt.figure(figsize=(10, 5))
    plt.bar(x, wins)
    plt.xticks(x, families, rotation=20)
    plt.title("Win count by family")
    plt.tight_layout()
    plt.savefig(outdir / "dashboard_wins.png", dpi=140)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(x - 0.2, avg_final, width=0.4, label="avg final")
    plt.bar(x + 0.2, avg_best, width=0.4, label="avg best")
    plt.xticks(x, families, rotation=20)
    plt.yscale("log")
    plt.legend()
    plt.title("Average final and best gaps")
    plt.tight_layout()
    plt.savefig(outdir / "dashboard_gaps.png", dpi=140)
    plt.close()


def summarize(all_runs: List[Dict[str, Any]], threshold: float) -> Dict[str, Dict[str, Any]]:
    families = sorted({r["family"] for r in all_runs})
    winners = {}
    by_game_seed = {}
    for r in all_runs:
        key = (r["game"], r["seed"])
        by_game_seed.setdefault(key, []).append(r)
    for key, lst in by_game_seed.items():
        w = min(lst, key=lambda z: z["best_gap"])
        winners[key] = w["family"]

    out = {}
    baseline_best = np.array([r["best_gap"] for r in all_runs if r["family"] == "KOMWU"], dtype=np.float64)
    baseline_mean = float(np.mean(baseline_best)) if len(baseline_best) else 1.0

    for fam in families:
        lst = [r for r in all_runs if r["family"] == fam]
        finals = np.array([r["final_gap"] for r in lst], dtype=np.float64)
        bests = np.array([r["best_gap"] for r in lst], dtype=np.float64)
        hits = [r["threshold_hit"] for r in lst if r["threshold_hit"] > 0]
        out[fam] = {
            "wins": sum(1 for k in winners if winners[k] == fam),
            "avg_final": float(np.mean(finals)),
            "median_final": float(np.median(finals)),
            "avg_best": float(np.mean(bests)),
            "median_best": float(np.median(bests)),
            "oom_improvement_vs_komwu": float(math.log10(max(baseline_mean, 1e-12) / max(np.mean(bests), 1e-12))),
            "hit_rate": float(np.mean([1.0 if r["threshold_hit"] > 0 else 0.0 for r in lst])),
            "mean_time_to_hit": float(np.mean(hits)) if hits else float("nan"),
            "avg_best_iter": float(np.mean([r["best_iter"] for r in lst])),
        }
    return out


def detect_smoke_mode(game_count: int, seed_count: int, sweep_iters: int, final_iters: int) -> bool:
    load = game_count * seed_count * (sweep_iters + final_iters)
    return load > 30000


def best_hparams(all_runs: List[Dict[str, Any]], family: str) -> Dict[str, Any]:
    lst = [r for r in all_runs if r["family"] == family]
    if not lst:
        return {}
    best = min(lst, key=lambda r: r["best_gap"])
    c = best["config"]
    return {"eta": c.eta, "L": c.L, "tau": c.tau, "refresh": c.refresh, "schedule": c.schedule}


def predictive_commentary(all_runs: List[Dict[str, Any]]) -> str:
    small = [r for r in all_runs if any(x in r["game"] for x in ["kuhn", "onecard"]) and "mini_leduc" not in r["game"]]
    leduc = [r for r in all_runs if "mini_leduc" in r["game"]]
    def fam_avg(rs, fam):
        vals = [r["best_gap"] for r in rs if r["family"] == fam]
        return float(np.mean(vals)) if vals else float("nan")
    rt_small = fam_avg(small, "KOMWU-RT")
    base_small = fam_avg(small, "KOMWU")
    rt_leduc = fam_avg(leduc, "KOMWU-RT")
    base_leduc = fam_avg(leduc, "KOMWU")
    if math.isnan(rt_small) or math.isnan(rt_leduc):
        return "Insufficient data for transfer comment."
    improve_small = base_small - rt_small
    improve_leduc = base_leduc - rt_leduc
    if improve_leduc > improve_small:
        return "RT appears more useful in larger/structured games (mini-Leduc) than in smallest games."
    return "RT appears similarly useful or more useful in smallest games than mini-Leduc."


def maybe_crosscheck_openspiel() -> str:
    try:
        import pyspiel  # type: ignore # noqa: F401
        return "OpenSpiel detected (optional cross-check available but not used in this script run)."
    except Exception:
        return "OpenSpiel not available; using in-file exact exploitability." 


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=str, default=DEFAULT_OUTDIR)
    parser.add_argument("--sweep-iters", type=int, default=DEFAULT_SWEEP_ITERS)
    parser.add_argument("--final-iters", type=int, default=DEFAULT_FINAL_ITERS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--save-plots", action="store_true", default=DEFAULT_SAVE_PLOTS)
    parser.add_argument("--no-save-plots", action="store_true")
    parser.add_argument("--smoke", action="store_true", default=DEFAULT_SMOKE)
    parser.add_argument("--seeds", type=int, nargs="*", default=DEFAULT_SEEDS)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    save_plots = args.save_plots and (not args.no_save_plots)

    smoke = bool(args.smoke)
    if detect_smoke_mode(len(DEFAULT_GAME_SPECS), len(args.seeds), args.sweep_iters, args.final_iters):
        smoke = True

    if smoke:
        game_specs = [("kuhn", {"deck_size": 3}), ("gkuhn", {"deck_size": 5}), ("onecard", {"deck_size": 6}), ("mini_leduc", {"ranks": 3})]
        seeds = args.seeds[:2]
        sweep_iters = min(120, args.sweep_iters)
        final_iters = min(350, args.final_iters)
    else:
        game_specs = DEFAULT_GAME_SPECS
        seeds = args.seeds
        sweep_iters = args.sweep_iters
        final_iters = args.final_iters

    games = build_games(game_specs)
    families = ["KOMWU", "KOMWU-EO", "KOMWU-RT", "KOMWU-EO-RT"]

    per_game_best: Dict[str, Dict[str, Dict[str, Any]]] = {}
    all_runs: List[Dict[str, Any]] = []

    t0 = time.time()
    for game in games:
        per_game_best[game.name] = {}
        for fam in families:
            sweep_candidates = family_grid(fam, smoke)
            best_per_seed: List[Dict[str, Any]] = []
            for sd in seeds:
                random.seed(sd)
                np.random.seed(sd)
                sweep_results = []
                for cfg in sweep_candidates:
                    res = run_config(game, cfg, sweep_iters, args.threshold, keep_curve=False)
                    sweep_results.append(res)
                winner = choose_best(sweep_results)
                final_res = run_config(game, winner["config"], final_iters, args.threshold, keep_curve=True)
                final_res.update({"family": fam, "game": game.name, "seed": sd})
                all_runs.append(final_res)
                best_per_seed.append(final_res)
            best_seed_run = min(best_per_seed, key=lambda r: r["best_gap"])
            per_game_best[game.name][fam] = best_seed_run

    if save_plots:
        plot_curves(per_game_best, outdir)
        aggregate_plots(all_runs, final_iters, outdir)

    summary = summarize(all_runs, args.threshold)
    if save_plots:
        dashboard(summary, outdir)

    # final markdown report
    wins_sorted = sorted(summary.items(), key=lambda kv: kv[1]["wins"], reverse=True)
    winner_family = wins_sorted[0][0] if wins_sorted else "N/A"

    hp_komwu = best_hparams(all_runs, "KOMWU")
    hp_eo = best_hparams(all_runs, "KOMWU-EO")
    hp_rt = best_hparams(all_runs, "KOMWU-RT")
    hp_eort = best_hparams(all_runs, "KOMWU-EO-RT")

    md_lines = [
        "# Small Poker Exact KOMWU/EO/RT Battery Report",
        "",
        f"- Run mode: {'SMOKE' if smoke else 'FULL'}",
        f"- Games: {', '.join(g.name for g in games)}",
        f"- Seeds: {seeds}",
        f"- Sweep iterations: {sweep_iters}",
        f"- Final iterations: {final_iters}",
        f"- Precision threshold: {args.threshold}",
        f"- Exploitability engine: {maybe_crosscheck_openspiel()}",
        "",
        "## Family dashboard",
    ]
    for fam, s in summary.items():
        md_lines.append(f"- **{fam}**: wins={s['wins']}, avg_final={s['avg_final']:.6g}, median_final={s['median_final']:.6g}, avg_best={s['avg_best']:.6g}, hit_rate={s['hit_rate']:.3f}, mean_hit={s['mean_time_to_hit']:.2f}")

    md_lines += [
        "",
        "## Transfer-focused summary",
        f"- Family winning most often: **{winner_family}**",
        f"- Best overall KOMWU eta: {hp_komwu.get('eta', 'N/A')}",
        f"- Best overall EO eta/L: eta={hp_eo.get('eta', 'N/A')}, L={hp_eo.get('L', 'N/A')}",
        f"- Best overall RT eta/tau/schedule: eta={hp_rt.get('eta', 'N/A')}, tau={hp_rt.get('tau', 'N/A')}, schedule={hp_rt.get('schedule', 'N/A')}",
        f"- Best overall EO-RT eta/L/tau/schedule: eta={hp_eort.get('eta', 'N/A')}, L={hp_eort.get('L', 'N/A')}, tau={hp_eort.get('tau', 'N/A')}, schedule={hp_eort.get('schedule', 'N/A')}",
        f"- RT structured-game effect: {predictive_commentary(all_runs)}",
    ]

    report_md = "\n".join(md_lines)
    (outdir / "report.md").write_text(report_md, encoding="utf-8")

    # machine summary
    jdump = {
        "smoke": smoke,
        "games": [g.name for g in games],
        "seeds": seeds,
        "sweep_iters": sweep_iters,
        "final_iters": final_iters,
        "summary": summary,
        "winner_family": winner_family,
        "best_hparams": {
            "KOMWU": hp_komwu,
            "KOMWU-EO": hp_eo,
            "KOMWU-RT": hp_rt,
            "KOMWU-EO-RT": hp_eort,
        },
        "elapsed_sec": time.time() - t0,
    }
    (outdir / "summary.json").write_text(json.dumps(jdump, indent=2), encoding="utf-8")

    print(report_md)
    print(f"\nArtifacts saved in: {outdir}")


if __name__ == "__main__":
    main()
