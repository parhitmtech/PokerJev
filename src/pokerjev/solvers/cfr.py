"""CFR+ with exact best responses, on the public tree of a ``LimitGame``.

**Vectorized over private cards.** Every decision node holds a ``[n_cards, n_actions]`` regret table and strategy
for the player to act, one row per information set (own card) at that node. A traversal carries both players'
reach probabilities as ``[n_cards]`` vectors and returns their counterfactual values as ``[n_cards]`` vectors; at
a terminal, the values are a matrix-vector product with the chance-weighted payoff matrix, which also zeroes
impossible deals (both players holding the same card).

**CFR+** (Tammelin 2014): regret-matching+ (cumulative regrets floored at zero), alternating updates (player 0 then
player 1 each iteration), and the average strategy weighted linearly by iteration. The average strategy converges
to a Nash equilibrium; its exploitability is the measure of distance.

**Exploitability.** ``(BR0 + BR1) / 2``, where ``BRi`` is what a best-responding player ``i`` wins against the
other's fixed strategy. It is zero exactly at an equilibrium. A best response chooses, at each of its information
sets, the action with the highest counterfactual value; with perfect recall that is a full best response.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from pokerjev.solvers.limit_games import LimitGame, Node


@dataclass
class SolveLog:
    iterations: List[int] = field(default_factory=list)
    exploitability: List[float] = field(default_factory=list)
    game_value: List[float] = field(default_factory=list)


class CFRPlus:
    """``plus=False`` gives vanilla CFR (regrets not floored, uniform averaging) for comparison."""

    def __init__(self, game: LimitGame, plus: bool = True):
        self.game = game
        self.plus = plus
        n = game.n_cards
        self.regret = [np.zeros((n, len(d.actions))) for d in game.decision_nodes]
        self.strategy_sum = [np.zeros((n, len(d.actions))) for d in game.decision_nodes]
        self.t = 0

    # ------------------------------------------------------------------ strategies

    def current(self, node: Node) -> np.ndarray:
        r = np.maximum(self.regret[node.index], 0.0)  # regret matching uses positive regrets only
        total = r.sum(1, keepdims=True)
        uniform = np.full_like(r, 1.0 / r.shape[1])
        return np.where(total > 0, r / np.where(total > 0, total, 1), uniform)

    def average(self) -> List[np.ndarray]:
        out = []
        for s in self.strategy_sum:
            total = s.sum(1, keepdims=True)
            out.append(np.where(total > 0, s / np.where(total > 0, total, 1), 1.0 / s.shape[1]))
        return out

    # ------------------------------------------------------------------ CFR+

    def iterate(self, iterations: int = 1) -> None:
        reach0, reach1 = self.game.initial_reach()
        for _ in range(iterations):
            self.t += 1
            for player in (0, 1):
                self._cfr(self.game.root, reach0, reach1, player)

    def _cfr(self, node: Node, reach0: np.ndarray, reach1: np.ndarray, update: int) -> Tuple[np.ndarray, np.ndarray]:
        if node.kind == "terminal":
            return self.game.terminal_values(node, reach0, reach1)
        if node.kind == "chance":
            v0 = np.zeros_like(reach0)
            v1 = np.zeros_like(reach1)
            for child in node.children.values():
                a, b = self._cfr(child, reach0, reach1, update)
                v0 += a
                v1 += b
            return v0, v1

        p = node.player
        sigma = self.current(node)
        v0 = np.zeros_like(reach0)
        v1 = np.zeros_like(reach1)
        action_values = np.zeros_like(sigma)
        for k, a in enumerate(node.actions):
            if p == 0:
                c0, c1 = self._cfr(node.children[a], reach0 * sigma[:, k], reach1, update)
            else:
                c0, c1 = self._cfr(node.children[a], reach0, reach1 * sigma[:, k], update)
            action_values[:, k] = c0 if p == 0 else c1
            if p == 0:
                v0 += sigma[:, k] * c0
                v1 += c1
            else:
                v0 += c0
                v1 += sigma[:, k] * c1
        if p == update:
            mine = v0 if p == 0 else v1
            regret = self.regret[node.index] + action_values - mine[:, None]
            self.regret[node.index] = np.maximum(regret, 0.0) if self.plus else regret
            reach = reach0 if p == 0 else reach1
            weight = self.t if self.plus else 1.0
            self.strategy_sum[node.index] += weight * reach[:, None] * sigma
        return v0, v1

    # ------------------------------------------------------------------ evaluation

    def solve(self, iterations: int, log_every: int = 0) -> SolveLog:
        log = SolveLog()
        for i in range(1, iterations + 1):
            self.iterate()
            if log_every and (i % log_every == 0 or i == iterations):
                avg = self.average()
                log.iterations.append(i)
                log.exploitability.append(exploitability(self.game, avg))
                log.game_value.append(expected_value(self.game, avg))
        return log


def _strategy_at(strategies, node: Node) -> np.ndarray:
    return strategies[node.index]


def _values(game: LimitGame, node: Node, reach0, reach1, strategies, best_responder: int = -1):
    """Counterfactual values of both players. ``best_responder`` (0 or 1) maximizes instead of following its
    strategy; its own reach is then irrelevant (the counterfactual value does not depend on it)."""
    if node.kind == "terminal":
        return game.terminal_values(node, reach0, reach1)
    if node.kind == "chance":
        v0, v1 = np.zeros(game.n_cards), np.zeros(game.n_cards)
        for child in node.children.values():
            a, b = _values(game, child, reach0, reach1, strategies, best_responder)
            v0 += a
            v1 += b
        return v0, v1
    p = node.player
    sigma = _strategy_at(strategies, node)
    v0, v1 = np.zeros(game.n_cards), np.zeros(game.n_cards)
    best = np.full(game.n_cards, -np.inf)
    for k, a in enumerate(node.actions):
        r0 = reach0 * sigma[:, k] if (p == 0 and best_responder != 0) else reach0
        r1 = reach1 * sigma[:, k] if (p == 1 and best_responder != 1) else reach1
        c0, c1 = _values(game, node.children[a], r0, r1, strategies, best_responder)
        if p == best_responder:
            best = np.maximum(best, c0 if p == 0 else c1)
            if p == 0:
                v1 += c1  # unused by the caller; kept for symmetry
            else:
                v0 += c0
        elif p == 0:
            v0 += sigma[:, k] * c0
            v1 += c1
        else:
            v0 += c0
            v1 += sigma[:, k] * c1
    if p == best_responder:
        if p == 0:
            v0 = best
        else:
            v1 = best
    return v0, v1


def best_response_value(game: LimitGame, strategies: List[np.ndarray], player: int) -> float:
    """What ``player`` wins per game, in chips, by best-responding to ``strategies`` of the other player."""
    r0, r1 = game.initial_reach()
    v0, v1 = _values(game, game.root, r0, r1, strategies, best_responder=player)
    # Counterfactual values exclude the player's own reach; weight each hand by its starting probability.
    return float(r0 @ v0) if player == 0 else float(r1 @ v1)


def expected_value(game: LimitGame, strategies: List[np.ndarray]) -> float:
    """Player 0's expected winnings per game when both players follow ``strategies``."""
    r0, r1 = game.initial_reach()
    v0, _ = _values(game, game.root, r0, r1, strategies)
    return float(r0 @ v0)


def exploitability(game: LimitGame, strategies: List[np.ndarray]) -> float:
    """Mean of both best-response values, in chips per game: 0 exactly at a Nash equilibrium."""
    return 0.5 * (best_response_value(game, strategies, 0) + best_response_value(game, strategies, 1))


def uniform_strategy(game: LimitGame) -> List[np.ndarray]:
    return [np.full((game.n_cards, len(d.actions)), 1.0 / len(d.actions)) for d in game.decision_nodes]


def strategy_table(game: LimitGame, strategies: List[np.ndarray]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """``{history: {card: {action: probability}}}`` for reading and saving a strategy."""
    out = {}
    for node in game.decision_nodes:
        rows = {}
        for c in range(game.n_cards):
            rows[game.card_label(c)] = {
                a: round(float(p), 6) for a, p in zip(node.actions, strategies[node.index][c])
            }
        out[f"P{node.player}:{node.history or '(root)'}"] = rows
    return out
