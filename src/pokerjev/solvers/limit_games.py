"""Small two-player limit poker games, built as an explicit public tree for exact solving.

Kuhn and Leduc hold'em are the standard benchmarks for equilibrium solvers because they are small enough to solve
exactly yet keep what makes poker hard: hidden cards, bluffing, and (in Leduc) a public card that changes hand
strength between betting rounds.

* **Kuhn poker:** three cards (J, Q, K); ante 1; one card each; one betting round; bet size 1; at most one bet.
  The first player's equilibrium value is -1/18.
* **Leduc hold'em:** six cards (J, Q, K in two suits); ante 1; one private card each; a betting round, then one
  public card and a second round; bet sizes 2 then 4; at most two raises per round. A player who pairs the board
  wins, otherwise the higher card; equal ranks split.

**Public tree.** A node is a public state: the betting so far, the board card, both contributions. Private cards
are not in the tree; solvers carry a vector over them. A player's information set is then (public node, own card),
so one visit to a node handles every information set there at once.

Private hands are card indices ``0..n_cards-1`` with rank ``card // suits``. Player 0 acts first in every round.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

FOLD, CALL, RAISE = "f", "c", "r"  # CALL is a check when nothing is owed


@dataclass
class Node:
    kind: str  # "decision", "chance" or "terminal"
    history: str  # betting so far: actions, '/' between rounds, then the board card's index after the '/'
    player: int = -1  # decision nodes: who acts
    actions: List[str] = field(default_factory=list)
    children: Dict[object, "Node"] = field(default_factory=dict)  # action -> node, or board card -> node
    contrib: tuple = (0, 0)  # chips each player has put in
    board: Optional[int] = None
    folder: int = -1  # terminal: who folded (-1 for a showdown)
    index: int = -1  # decision nodes: position in Game.decision_nodes

    def __repr__(self):
        return f"Node({self.kind}, {self.history!r})"


class LimitGame:
    def __init__(self, name: str, ranks: int, suits: int, bet_sizes: List[int], max_raises: int, ante: int = 1):
        self.name = name
        self.ranks, self.suits = ranks, suits
        self.n_cards = ranks * suits
        self.bet_sizes = bet_sizes  # one per betting round; a board card is dealt between rounds
        self.max_raises = max_raises
        self.ante = ante
        self.decision_nodes: List[Node] = []
        self.root = self._build_round(0, "", (ante, ante), None)
        self._weights = {}

    def rank(self, card: int) -> int:
        return card // self.suits

    def card_label(self, card: int) -> str:
        """J, Q, K (Kuhn); J0, J1, ... with the suit (Leduc)."""
        return "JQKA"[self.rank(card)] + (str(card % self.suits) if self.suits > 1 else "")

    # ------------------------------------------------------------------ tree

    def _build_round(self, rnd, history, contrib, board, actions_so_far="", raises=0):
        """The node after ``actions_so_far`` in round ``rnd``."""
        player = len(actions_so_far) % 2
        owed = abs(contrib[0] - contrib[1])
        legal = ([FOLD] if owed else []) + [CALL] + ([RAISE] if raises < self.max_raises else [])
        node = Node("decision", history + actions_so_far, player=player, actions=legal, contrib=contrib, board=board)
        node.index = len(self.decision_nodes)
        self.decision_nodes.append(node)
        bet = self.bet_sizes[rnd]
        for a in legal:
            seq = actions_so_far + a
            if a == FOLD:
                node.children[a] = Node("terminal", history + seq, contrib=contrib, board=board, folder=player)
            elif a == CALL:
                c = list(contrib)
                c[player] = max(contrib)
                c = tuple(c)
                if len(seq) >= 2:  # a check behind a check, or a call: the round ends
                    node.children[a] = self._end_round(rnd, history + seq, c, board)
                else:
                    node.children[a] = self._build_round(rnd, history, c, board, seq, raises)
            else:
                c = list(contrib)
                c[player] = max(contrib) + bet
                node.children[a] = self._build_round(rnd, history, tuple(c), board, seq, raises + 1)
        return node

    def _end_round(self, rnd, history, contrib, board):
        if rnd + 1 == len(self.bet_sizes):
            return Node("terminal", history, contrib=contrib, board=board)
        chance = Node("chance", history + "/", contrib=contrib)
        for b in range(self.n_cards):
            chance.children[b] = self._build_round(rnd + 1, f"{history}/{b}:", contrib, b)
        return chance

    # ------------------------------------------------------------------ payoffs

    def showdown_sign(self, board: Optional[int]) -> np.ndarray:
        """``[n, n]``: +1 where player 0's card beats player 1's, -1 where it loses, 0 for a split."""
        r = np.array([self.rank(c) for c in range(self.n_cards)])
        if board is None:
            strength = r
        else:
            strength = np.where(r == self.rank(board), 100, r)  # pairing the board beats any high card
        return np.sign(strength[:, None] - strength[None, :]).astype(float)

    def weights(self, board: Optional[int]) -> np.ndarray:
        """``[n, n]``: chance probability of each (card0, card1) deal, and of ``board`` too when there is one.
        Zero where cards collide."""
        if board not in self._weights:
            n = self.n_cards
            w = 1.0 - np.eye(n)
            if board is None:
                w /= n * (n - 1)
            else:
                w[board, :] = 0
                w[:, board] = 0
                w /= n * (n - 1) * (n - 2)
            self._weights[board] = w
        return self._weights[board]

    def initial_reach(self):
        """Both players' reach at the root: every card, since chance probabilities are in the payoffs."""
        return np.ones(self.n_cards), np.ones(self.n_cards)

    def terminal_values(self, node: Node, reach0, reach1):
        """Counterfactual values of both players at a terminal: ``[..., n]``, NumPy or torch like the reaches."""
        u = self._utility_like(node, reach1)
        return reach1 @ u.T, -(reach0 @ u)

    def _utility_like(self, node: Node, like):
        if not type(like).__module__.startswith("torch"):
            return self.terminal_utility(node)
        key = (id(node), like.device, like.dtype)
        cache = self.__dict__.setdefault("_torch_utility", {})
        if key not in cache:
            import torch

            cache[key] = torch.as_tensor(self.terminal_utility(node), dtype=like.dtype, device=like.device)
        return cache[key]

    def batched(self, batch: int, device="cpu", dtype=None) -> "BatchedLimitGame":
        """The same game for ``batch`` independent strategy profiles at once, on torch (e.g. many opponents)."""
        return BatchedLimitGame(self, batch, device, dtype)

    def terminal_utility(self, node: Node) -> np.ndarray:
        """``[n, n]``: player 0's payoff for each deal at this terminal, already weighted by chance."""
        w = self.weights(node.board)
        if node.folder >= 0:
            lost = node.contrib[node.folder]
            return w * (-lost if node.folder == 0 else lost)
        return w * self.showdown_sign(node.board) * node.contrib[0]


class BatchedLimitGame:
    """A ``LimitGame`` with a leading batch dimension: reaches ``[B, n]``, strategies ``[B, n, actions]``. The tree and
    payoffs are shared; only the strategies differ across the batch."""

    def __init__(self, game: LimitGame, batch: int, device="cpu", dtype=None):
        import torch

        self.game, self.batch = game, batch
        self.device, self.dtype = torch.device(device), dtype or torch.float64
        self.root, self.decision_nodes, self.n_cards, self.name = game.root, game.decision_nodes, game.n_cards, game.name

    def initial_reach(self):
        import torch

        ones = torch.ones(self.batch, self.n_cards, dtype=self.dtype, device=self.device)
        return ones, ones.clone()

    def terminal_values(self, node, reach0, reach1):
        return self.game.terminal_values(node, reach0, reach1)

    def card_label(self, card: int) -> str:
        return self.game.card_label(card)


def kuhn() -> LimitGame:
    return LimitGame("kuhn", ranks=3, suits=1, bet_sizes=[1], max_raises=1)


def leduc() -> LimitGame:
    return LimitGame("leduc", ranks=3, suits=2, bet_sizes=[2, 4], max_raises=2)


GAMES = {"kuhn": kuhn, "leduc": leduc}
