"""Play many Leduc hands at once on torch: each hand against its own episode's opponent, no per-hand Python.

The public tree is flattened into lookup arrays (node kind, actor, children, action codes, and the payoffs at
terminals), so a batch of hands advances one action per step, at most 9 steps. Every hand belongs to an *episode*
(one hidden opponent); the learner's seat is given per hand.

Strategies are packed as ``[decision nodes, episodes, cards, 3]`` (missing actions zero). The learner's tables may
have one episode, broadcast to all.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List

import torch

from pokerjev.solvers.limit_games import CALL, FOLD, RAISE, LimitGame

ACTION_CODE = {FOLD: 0, CALL: 1, RAISE: 2}
MAX_ACTIONS = 8  # at most 4 actions per betting round in Leduc (e.g. check, raise, raise, call)
DECISION, CHANCE, TERMINAL = 0, 1, 2


@dataclass
class FlatTree:
    kind: torch.Tensor  # [N]
    player: torch.Tensor  # [N]
    decision_index: torch.Tensor  # [N], -1 off decision nodes
    child: torch.Tensor  # [N, 3]: child by action slot (decision) ...
    chance_child: torch.Tensor  # [N, cards]: ... or by board card (chance)
    action_code: torch.Tensor  # [N, 3]: FOLD/CALL/RAISE code of each slot, -1 if none
    folder: torch.Tensor  # [N], -1 for showdown
    contrib: torch.Tensor  # [N, 2]
    root: int


@lru_cache(maxsize=None)
def flatten(game: LimitGame, device: str = "cpu") -> FlatTree:
    nodes, order = {}, []

    def visit(node):
        nodes[id(node)] = len(order)
        order.append(node)
        for child in node.children.values():
            visit(child)

    visit(game.root)
    n = len(order)
    kind = torch.full((n,), TERMINAL)
    player = torch.full((n,), -1)
    dec = torch.full((n,), -1)
    child = torch.full((n, 3), -1)
    chance_child = torch.full((n, game.n_cards), -1)
    code = torch.full((n, 3), -1)
    folder = torch.full((n,), -1)
    contrib = torch.zeros((n, 2))
    for i, node in enumerate(order):
        contrib[i] = torch.tensor(node.contrib, dtype=torch.float)
        if node.kind == "decision":
            kind[i], player[i], dec[i] = DECISION, node.player, node.index
            for k, a in enumerate(node.actions):
                child[i, k] = nodes[id(node.children[a])]
                code[i, k] = ACTION_CODE[a]
        elif node.kind == "chance":
            kind[i] = CHANCE
            for b, c in node.children.items():
                chance_child[i, b] = nodes[id(c)]
        else:
            folder[i] = node.folder
    dev = torch.device(device)
    return FlatTree(*(t.to(dev) for t in (kind, player, dec, child, chance_child, code, folder, contrib)), root=0)


def pack(tables: List[torch.Tensor]) -> torch.Tensor:
    """Per-node ``[E, cards, actions]`` tables -> ``[nodes, E, cards, 3]``, padding missing actions with zeros."""
    e, n = tables[0].shape[0], tables[0].shape[1]
    out = torch.zeros(len(tables), e, n, 3, dtype=tables[0].dtype, device=tables[0].device)
    for i, t in enumerate(tables):
        out[i, :, :, : t.shape[-1]] = t
    return out


@dataclass
class Hands:
    """A batch of played hands. Cards are 0..5 (rank = card // 2); seats 0 and 1."""

    cards: torch.Tensor  # [G, 2]: each seat's private card
    board: torch.Tensor  # [G]: the public card (dealt or not)
    board_dealt: torch.Tensor  # [G] bool: the hand reached the second round
    actions: torch.Tensor  # [G, 8]: action codes in order, -1 after the end
    actors: torch.Tensor  # [G, 8]: seat that took each action, -1 after the end
    decisions: torch.Tensor  # [G, 8]: decision-node index of each action, -1 after the end
    showdown: torch.Tensor  # [G] bool: cards were revealed
    payoff0: torch.Tensor  # [G]: chips won by seat 0
    learner_seat: torch.Tensor  # [G]
    episode: torch.Tensor  # [G]


def strength(game: LimitGame, cards: torch.Tensor, board: torch.Tensor) -> torch.Tensor:
    rank = cards // game.suits
    return torch.where(rank == (board // game.suits), 100, rank)


def play(
    game: LimitGame,
    learner: torch.Tensor,
    opponent: torch.Tensor,
    learner_seat: torch.Tensor,
    episode: torch.Tensor,
    generator: torch.Generator | None = None,
) -> Hands:
    """Play ``len(episode)`` hands. ``learner`` and ``opponent`` are packed tables (``pack``); hand ``g`` uses
    episode ``episode[g]``'s opponent (and learner table, unless the learner has a single episode)."""
    device = opponent.device
    tree = flatten(game, str(device))
    g = episode.shape[0]
    ar = torch.arange(g, device=device)
    deal = torch.rand(g, game.n_cards, generator=generator, device=device).argsort(1)
    cards, board = deal[:, :2], deal[:, 2]
    learner_episode = episode if learner.shape[1] > 1 else torch.zeros_like(episode)

    node = torch.full((g,), tree.root, device=device)
    actions = torch.full((g, MAX_ACTIONS), -1, device=device)
    actors = torch.full((g, MAX_ACTIONS), -1, device=device)
    decisions = torch.full((g, MAX_ACTIONS), -1, device=device)
    count = torch.zeros(g, dtype=torch.long, device=device)
    board_dealt = torch.zeros(g, dtype=torch.bool, device=device)

    for _ in range(2 * MAX_ACTIONS + 2):
        kind = tree.kind[node]
        at_chance = kind == CHANCE
        if bool(at_chance.any()):
            board_dealt |= at_chance
            node = torch.where(at_chance, tree.chance_child[node, board], node)
            kind = tree.kind[node]
        acting = kind == DECISION
        if not bool(acting.any()):
            break
        seat = tree.player[node].clamp(min=0)
        d = tree.decision_index[node].clamp(min=0)
        card = cards[ar, seat]
        is_learner = seat == learner_seat
        probs = torch.where(
            is_learner.unsqueeze(1),
            learner[d, learner_episode, card],
            opponent[d, episode, card],
        )
        probs = torch.where(acting.unsqueeze(1), probs, torch.tensor([0.0, 1.0, 0.0], dtype=probs.dtype, device=device))
        slot = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        pos = count.clamp(max=MAX_ACTIONS - 1)
        actions[ar[acting], pos[acting]] = tree.action_code[node, slot][acting]
        actors[ar[acting], pos[acting]] = seat[acting]
        decisions[ar[acting], pos[acting]] = d[acting]
        count += acting.long()
        node = torch.where(acting, tree.child[node, slot], node)

    folder = tree.folder[node]
    contrib = tree.contrib[node]
    sign = torch.sign(strength(game, cards[:, 0], board) - strength(game, cards[:, 1], board)).to(contrib.dtype)
    payoff0 = torch.where(folder == 0, -contrib[:, 0], torch.where(folder == 1, contrib[:, 1], sign * contrib[:, 0]))
    return Hands(cards, board, board_dealt, actions, actors, decisions, folder < 0, payoff0, learner_seat, episode)
