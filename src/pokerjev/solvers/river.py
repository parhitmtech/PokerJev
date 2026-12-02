"""River subgames of PokerJev's hold'em, solved exactly over every two-card hand.

A river subgame starts after the last card is dealt: a fixed board, a pot both players have put in equally, the
stacks behind, and each player's *range*, a probability for each two-card hand they could hold given the
betting so far. Player 0 is the big blind, first to act on the river.

**Betting abstraction.** The game allows any raise size, which no tree can hold, so bets come from a menu: given
fractions of the pot (after calling) plus all-in, at most ``max_raises`` bets and raises in total (the game's own
cap is two). Fold, check and call are always exact.

**Hands.** The 1,326 two-card combinations, minus those that use a board card: 1,081. A player's information set is
(public betting node, own hand), so each decision node holds a ``[1081, actions]`` strategy. Showdowns use one
``[1081, 1081]`` matrix of +1/0/-1 outcomes, and one ``[1081, 1081]`` matrix that is 0 where two hands share a card
and is normalized so that values come out in chips per subgame. Every terminal reuses those two matrices, scaled by
the contributions there.

The interface (``root``, ``decision_nodes``, ``n_cards``, ``initial_reach``, ``terminal_values``) is the one
``pokerjev.solvers.cfr`` solves, the same as Kuhn's and Leduc's.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence

import numpy as np

from pokerjev.hands import reference
from pokerjev.solvers.limit_games import CALL, FOLD, Node

RANKS, SUITS = "23456789TJQKA", "cdhs"


def card_id(text: str) -> int:
    return SUITS.index(text[1]) * 13 + RANKS.index(text[0])


def card_text(cid: int) -> str:
    return RANKS[cid % 13] + SUITS[cid // 13]


class RiverTree:
    """The river betting tree for a pot (split equally), the stacks behind, and a bet menu. Shared by ``RiverGame``
    (one board, NumPy) and ``RiverBatch`` (many boards, torch), so both solve exactly the same game."""

    def __init__(self, pot: int, stack: int, bet_fractions=(0.5, 1.0), allin: bool = True, max_raises: int = 2):
        self.pot, self.stack = pot, stack
        self.bet_fractions, self.allin, self.max_raises = tuple(bet_fractions), allin, max_raises
        self.decision_nodes: List[Node] = []
        half = pot // 2
        self.root = self._build("", (half, half), player=0, raises=0)

    def _bet_sizes(self, contrib, player) -> List[int]:
        owed = max(contrib) - contrib[player]
        behind = self.pot // 2 + self.stack - contrib[player]  # chips this player still has
        room = behind - owed  # what a raise can add on top of the call
        if room <= 0:
            return []
        pot_after_call = sum(contrib) + owed
        sizes = {min(max(int(round(f * pot_after_call)), 1), room) for f in self.bet_fractions}
        if self.allin:
            sizes.add(room)
        return sorted(sizes)

    def _build(self, history, contrib, player, raises) -> Node:
        owed = max(contrib) - contrib[player]
        bets = self._bet_sizes(contrib, player) if raises < self.max_raises else []
        actions = ([FOLD] if owed else []) + [CALL] + [f"b{s}" for s in bets]
        node = Node("decision", history, player=player, actions=actions, contrib=contrib)
        node.index = len(self.decision_nodes)
        self.decision_nodes.append(node)
        for a in actions:
            seq = f"{history}-{a}" if history else a
            if a == FOLD:
                node.children[a] = Node("terminal", seq, contrib=contrib, folder=player)
            elif a == CALL:
                c = list(contrib)
                c[player] = max(contrib)
                if owed or history:  # a call, or a check behind a check: showdown
                    node.children[a] = Node("terminal", seq, contrib=tuple(c))
                else:
                    node.children[a] = self._build(seq, tuple(c), 1 - player, raises)
            else:
                c = list(contrib)
                c[player] = max(contrib) + int(a[1:])
                node.children[a] = self._build(seq, tuple(c), 1 - player, raises + 1)
        return node


class RiverGame:
    def __init__(
        self,
        board: Sequence[str],
        pot: int,
        stack: int,
        ranges: Optional[Sequence[Dict[str, float]]] = None,
        bet_fractions: Sequence[float] = (0.5, 1.0),
        allin: bool = True,
        max_raises: int = 2,
    ):
        if len(board) != 5 or pot % 2:
            raise ValueError("a river subgame needs five board cards and an even pot (each player put in half)")
        self.name = "river"
        self.board = [card_id(c) for c in board]
        self.pot, self.stack = pot, stack
        self.bet_fractions, self.allin, self.max_raises = tuple(bet_fractions), allin, max_raises

        self.hands = [h for h in combinations(range(52), 2) if not set(h) & set(self.board)]
        self.n_cards = len(self.hands)  # the solver's name for "private states"
        self.index = {self.hand_key(h): i for i, h in enumerate(self.hands)}
        self.r0, self.r1 = (self._range(r) for r in (ranges or (None, None)))

        board_pairs = [(c // 13, c % 13) for c in self.board]
        strength = [reference.score([(a // 13, a % 13), (b // 13, b % 13)] + board_pairs) for a, b in self.hands]
        order = {s: k for k, s in enumerate(sorted(set(strength)))}
        self.strength = np.array([order[s] for s in strength])
        self.showdown = np.sign(self.strength[:, None] - self.strength[None, :]).astype(float)

        cards = np.array(self.hands)
        hits = np.zeros((self.n_cards, 52), dtype=bool)
        hits[np.arange(self.n_cards)[:, None], cards] = True
        compatible = ~(hits.astype(np.int32) @ hits.T.astype(np.int32)).astype(bool)
        z = self.r0 @ compatible.astype(float) @ self.r1
        if z <= 0:
            raise ValueError("the two ranges have no compatible pair of hands")
        self.weight = compatible / z
        self.weighted_showdown = self.weight * self.showdown

        tree = RiverTree(pot, stack, bet_fractions, allin, max_raises)
        self.root, self.decision_nodes = tree.root, tree.decision_nodes

    # ------------------------------------------------------------------ ranges

    @staticmethod
    def hand_key(hand) -> str:
        a, b = sorted(hand, key=lambda c: (c % 13, c // 13), reverse=True)
        return card_text(a) + card_text(b)

    def card_label(self, i: int) -> str:
        return self.hand_key(self.hands[i])

    def _range(self, weights: Optional[Dict[str, float]]) -> np.ndarray:
        if weights is None:
            return np.ones(self.n_cards)
        r = np.zeros(self.n_cards)
        for text, w in weights.items():
            a, b = card_id(text[:2]), card_id(text[2:])
            key = self.hand_key((a, b))
            if key not in self.index:
                raise ValueError(f"{text} uses a board card")
            r[self.index[key]] = w
        return r

    def initial_reach(self):
        return self.r0.copy(), self.r1.copy()

    # ------------------------------------------------------------------ payoffs

    def terminal_values(self, node: Node, reach0: np.ndarray, reach1: np.ndarray):
        if node.folder >= 0:
            won0 = -node.contrib[0] if node.folder == 0 else node.contrib[1]
            return won0 * (self.weight @ reach1), -won0 * (self.weight.T @ reach0)
        c = node.contrib[0]
        return c * (self.weighted_showdown @ reach1), -c * (self.weighted_showdown.T @ reach0)

    # ------------------------------------------------------------------ units

    def per_pot(self, chips: float) -> float:
        return chips / self.pot
