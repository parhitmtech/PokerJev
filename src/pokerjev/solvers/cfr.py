"""CFR+ with exact best responses, on a game's public tree.

**Vectorized over private states.** Every decision node holds a ``[n, actions]`` regret table and strategy for the
player to act, one row per information set (own private cards) at that node. A traversal carries both players'
reach probabilities as ``[n]`` vectors and returns their counterfactual values as ``[n]`` vectors; at a terminal,
the values are a matrix-vector product with a payoff matrix that also zeroes impossible deals (cards held twice).

**Batched.** Any leading dimensions are independent subgames solved in lockstep: vectors ``[..., n]``, strategies
``[..., n, actions]``. The same code runs on NumPy arrays (Kuhn, Leduc, a single river subgame on CPU) and on
torch tensors (a batch of river subgames on a GPU, where each terminal becomes one batched matrix multiply).

**CFR+** (Tammelin 2014): regret-matching+ (cumulative regrets floored at zero), alternating updates (player 0 then
player 1 each iteration), and the average strategy weighted linearly by iteration. The average strategy converges
to a Nash equilibrium; its exploitability is the measure of distance.

**Exploitability.** ``(BR0 + BR1) / 2``, where ``BRi`` is what a best-responding player ``i`` wins against the
other's fixed strategy. It is zero exactly at an equilibrium. A best response chooses, at each of its information
sets, the action with the highest counterfactual value; with perfect recall that is a full best response.

A game provides ``root``, ``decision_nodes``, ``initial_reach()`` and ``terminal_values(node, reach0, reach1)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from pokerjev.solvers.limit_games import Node

# ---------------------------------------------------------------------------------------------- backend helpers
# The only backend-specific code: everything else uses operators both NumPy and torch understand.


def _is_torch(x) -> bool:
    return type(x).__module__.startswith("torch")


def _where(cond, a, b):
    if _is_torch(cond):
        import torch

        return torch.where(cond, a, b)
    return np.where(cond, a, b)


def _maximum(a, b):
    if _is_torch(a):
        import torch

        return torch.maximum(a, b)
    return np.maximum(a, b)


def _zeros(like, shape):
    if _is_torch(like):
        import torch

        return torch.zeros(shape, dtype=like.dtype, device=like.device)
    return np.zeros(shape)


def _scalar(x):
    """A plain float for a single game; per-subgame values for a batch."""
    return float(x) if x.ndim == 0 else x


# ---------------------------------------------------------------------------------------------- CFR+


@dataclass
class SolveLog:
    iterations: List[int] = field(default_factory=list)
    exploitability: List = field(default_factory=list)
    game_value: List = field(default_factory=list)


class CFRPlus:
    """``plus=False`` gives vanilla CFR (regrets not floored, uniform averaging) for comparison."""

    def __init__(self, game, plus: bool = True):
        self.game = game
        self.plus = plus
        r0, _ = game.initial_reach()
        shape = tuple(r0.shape)
        self.regret = [_zeros(r0, shape + (len(d.actions),)) for d in game.decision_nodes]
        self.strategy_sum = [_zeros(r0, shape + (len(d.actions),)) for d in game.decision_nodes]
        self.t = 0

    @staticmethod
    def _normalize(x):
        total = x.sum(-1)[..., None]
        return _where(total > 0, x / _where(total > 0, total, 1.0), 1.0 / x.shape[-1])

    def current(self, node: Node):
        return self._normalize(self.regret[node.index].clip(min=0))  # regret matching: positive regrets only

    def average(self) -> List:
        return [self._normalize(s) for s in self.strategy_sum]

    def iterate(self, iterations: int = 1) -> None:
        reach0, reach1 = self.game.initial_reach()
        for _ in range(iterations):
            self.t += 1
            for player in (0, 1):
                self._cfr(self.game.root, reach0, reach1, player)

    def _cfr(self, node: Node, reach0, reach1, update: int) -> Tuple:
        if node.kind == "terminal":
            return self.game.terminal_values(node, reach0, reach1)
        if node.kind == "chance":
            v0, v1 = 0 * reach0, 0 * reach1
            for child in node.children.values():
                a, b = self._cfr(child, reach0, reach1, update)
                v0 = v0 + a
                v1 = v1 + b
            return v0, v1

        p = node.player
        sigma = self.current(node)
        v0, v1 = 0 * reach0, 0 * reach1
        action_values = 0 * sigma
        for k, a in enumerate(node.actions):
            if p == 0:
                c0, c1 = self._cfr(node.children[a], reach0 * sigma[..., k], reach1, update)
                action_values[..., k] = c0
                v0 = v0 + sigma[..., k] * c0
                v1 = v1 + c1
            else:
                c0, c1 = self._cfr(node.children[a], reach0, reach1 * sigma[..., k], update)
                action_values[..., k] = c1
                v0 = v0 + c0
                v1 = v1 + sigma[..., k] * c1
        if p == update:
            mine = v0 if p == 0 else v1
            regret = self.regret[node.index] + action_values - mine[..., None]
            self.regret[node.index] = regret.clip(min=0) if self.plus else regret
            reach = reach0 if p == 0 else reach1
            weight = self.t if self.plus else 1.0
            self.strategy_sum[node.index] += weight * reach[..., None] * sigma
        return v0, v1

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


# ---------------------------------------------------------------------------------------------- evaluation


def _stack_last(xs):
    if _is_torch(xs[0]):
        import torch

        return torch.stack(xs, dim=-1)
    return np.stack(xs, axis=-1)


def _values(game, node: Node, reach0, reach1, strategies, best_responder: int = -1, record=None):
    """Counterfactual values of both players. ``best_responder`` (0 or 1) maximizes instead of following its
    strategy; its own reach is then irrelevant (the counterfactual value does not depend on it). With ``record``
    (a dict), the best responder's per-action values at each of its nodes are stored there by node index."""
    if node.kind == "terminal":
        return game.terminal_values(node, reach0, reach1)
    if node.kind == "chance":
        v0, v1 = 0 * reach0, 0 * reach1
        for child in node.children.values():
            a, b = _values(game, child, reach0, reach1, strategies, best_responder, record)
            v0 = v0 + a
            v1 = v1 + b
        return v0, v1
    p = node.player
    sigma = strategies[node.index]
    v0, v1 = 0 * reach0, 0 * reach1
    best = None
    action_values = []
    for k, a in enumerate(node.actions):
        r0 = reach0 * sigma[..., k] if (p == 0 and best_responder != 0) else reach0
        r1 = reach1 * sigma[..., k] if (p == 1 and best_responder != 1) else reach1
        c0, c1 = _values(game, node.children[a], r0, r1, strategies, best_responder, record)
        if p == best_responder:
            mine = c0 if p == 0 else c1
            action_values.append(mine)
            best = mine if best is None else _maximum(best, mine)
            if p == 0:
                v1 = v1 + c1  # not meaningful for the caller; keeps both values the same shape
            else:
                v0 = v0 + c0
        elif p == 0:
            v0 = v0 + sigma[..., k] * c0
            v1 = v1 + c1
        else:
            v0 = v0 + c0
            v1 = v1 + sigma[..., k] * c1
    if p == best_responder:
        if record is not None:
            record[node.index] = _stack_last(action_values)
        if p == 0:
            v0 = best
        else:
            v1 = best
    return v0, v1


def best_response_to_mixture(game, strategies: List, weights, player: int) -> dict:
    """The best response of ``player`` to a *mixture* of opponents: ``strategies`` are batched ``[T, n, actions]``
    (one profile per opponent type, on a batched game) and ``weights [T]`` their probabilities.

    One action is chosen per information set for all types together: the one with the highest weighted sum of
    counterfactual values. Those values carry each type's reach along the path, so the choice also accounts for what
    the opponent's actions so far in the hand say about its type. Returns ``{node index: [n, actions]}`` one-hot
    tables for ``player``'s nodes; ties go to the first action."""
    r0, r1 = game.initial_reach()
    choice = {}
    _mixture_values(game, game.root, r0, r1, strategies, player, weights, choice)
    return choice


def _mixture_values(game, node: Node, reach0, reach1, strategies, player, weights, choice):
    """The best responder's counterfactual values ``[T, n]`` (per type), following its shared choices."""
    if node.kind == "terminal":
        v0, v1 = game.terminal_values(node, reach0, reach1)
        return v0 if player == 0 else v1
    if node.kind == "chance":
        return sum(_mixture_values(game, c, reach0, reach1, strategies, player, weights, choice)
                   for c in node.children.values())
    p = node.player
    sigma = strategies[node.index]
    children = []
    for k, a in enumerate(node.actions):
        r0 = reach0 * sigma[..., k] if p == 0 and p != player else reach0
        r1 = reach1 * sigma[..., k] if p == 1 and p != player else reach1
        children.append(_mixture_values(game, node.children[a], r0, r1, strategies, player, weights, choice))
    if p != player:
        return sum(children)  # the opponent's own probabilities are already in the reaches
    values = _stack_last(children)  # [T, n, actions]
    averaged = (weights[:, None, None] * values).sum(0)  # [n, actions]
    best = averaged.argmax(-1)
    if _is_torch(values):
        import torch

        onehot = torch.nn.functional.one_hot(best, len(node.actions)).to(values.dtype)
    else:
        onehot = np.eye(len(node.actions))[best]
    choice[node.index] = onehot
    return (values * onehot[None]).sum(-1)


def best_response_policy(game, strategies: List, player: int, tol: float = 1e-12):
    """A best response of ``player`` to ``strategies``: at each of its information sets, the action(s) with the
    highest counterfactual value (ties share probability evenly). Other players' nodes keep ``strategies``.

    Returns ``(policy, action_values)``: the full strategy profile with ``player`` best-responding, and the
    counterfactual action values ``{node index: [..., n, actions]}`` it was chosen from."""
    r0, r1 = game.initial_reach()
    record = {}
    _values(game, game.root, r0, r1, strategies, best_responder=player, record=record)
    policy = list(strategies)
    for index, q in record.items():
        top = q.max(-1)[..., None] if not _is_torch(q) else q.max(-1).values[..., None]
        best = (q >= top - tol * (1 + abs(top))) * 1.0
        policy[index] = best / best.sum(-1)[..., None]
    return policy, record


def best_response_value(game, strategies: List, player: int):
    """What ``player`` wins per game, in chips, by best-responding to ``strategies`` of the other player."""
    r0, r1 = game.initial_reach()
    v0, v1 = _values(game, game.root, r0, r1, strategies, best_responder=player)
    # Counterfactual values exclude the player's own reach; weight each hand by its starting probability.
    return _scalar((r0 * v0).sum(-1) if player == 0 else (r1 * v1).sum(-1))


def expected_value(game, strategies: List):
    """Player 0's expected winnings per game when both players follow ``strategies``."""
    r0, r1 = game.initial_reach()
    v0, _ = _values(game, game.root, r0, r1, strategies)
    return _scalar((r0 * v0).sum(-1))


def exploitability(game, strategies: List):
    """Mean of both best-response values, in chips per game: 0 exactly at a Nash equilibrium."""
    return 0.5 * (best_response_value(game, strategies, 0) + best_response_value(game, strategies, 1))


def uniform_strategy(game) -> List:
    r0, _ = game.initial_reach()
    return [_zeros(r0, tuple(r0.shape) + (len(d.actions),)) + 1.0 / len(d.actions) for d in game.decision_nodes]


def strategy_table(game, strategies: List) -> Dict[str, Dict[str, Dict[str, float]]]:
    """``{history: {private state: {action: probability}}}`` for reading and saving one game's strategy."""
    out = {}
    for node in game.decision_nodes:
        rows = {}
        for c in range(game.n_cards):
            rows[game.card_label(c)] = {
                a: round(float(p), 6) for a, p in zip(node.actions, strategies[node.index][c])
            }
        out[f"P{node.player}:{node.history or '(root)'}"] = rows
    return out
