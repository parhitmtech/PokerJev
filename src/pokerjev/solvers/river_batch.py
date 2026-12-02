"""Many river subgames solved at once, as batched tensor operations on a GPU.

``RiverGame`` solves one board on the CPU; a GPU only pays off when it has more work than one 1,081-hand subgame
offers. ``RiverBatch`` holds B subgames with the same pot, stacks and bet menu (so the same betting tree,
``RiverTree``) but different boards and ranges. ``CFRPlus`` solves them in lockstep: every vector gains a leading
batch dimension, and each terminal becomes one batched matrix multiply, ``[B, 1326, 1326] @ [B, 1326]``.

**Fixed shapes.** Every subgame uses all 1,326 two-card hands in the same order; hands that use a board card get
zero range weight and zero rows and columns in the matrices, so they never influence anything. Showdown strengths
come from eval7 (on the GPU, the Triton kernel when ``use_triton``).

**Memory.** Two ``[1326, 1326]`` matrices per subgame: 14 MB in float32, 28 MB in float64.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, Optional, Sequence, Tuple

import torch

from pokerjev.hands import eval7
from pokerjev.solvers.river import RiverTree, card_id

ALL_HANDS = list(combinations(range(52), 2))


class RiverBatch:
    def __init__(
        self,
        boards: Sequence[Sequence[str]],
        pot: int,
        stack: int,
        ranges: Optional[Sequence[Tuple[Optional[Dict[str, float]], Optional[Dict[str, float]]]]] = None,
        bet_fractions: Sequence[float] = (0.5, 1.0),
        allin: bool = True,
        max_raises: int = 2,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
        use_triton: bool = False,
    ):
        self.name = "river-batch"
        self.device, self.dtype = torch.device(device), dtype
        self.pot, self.stack = pot, stack
        b = len(boards)
        self.batch = b
        self.n_cards = len(ALL_HANDS)
        dev = self.device

        hands = torch.tensor(ALL_HANDS, device=dev)  # [1326, 2]
        board = torch.tensor([[card_id(c) for c in bd] for bd in boards], device=dev)  # [B, 5]
        if board.shape[1] != 5:
            raise ValueError("every board needs five cards")
        uses = torch.zeros(self.n_cards, 52, dtype=torch.bool, device=dev)
        uses[torch.arange(self.n_cards, device=dev).unsqueeze(1), hands] = True
        on_board = torch.zeros(b, 52, dtype=torch.bool, device=dev)
        on_board[torch.arange(b, device=dev).unsqueeze(1), board] = True
        self.valid = ~((uses.float() @ on_board.float().T).T > 0)  # [B, 1326]: hand avoids the board

        # Strengths: evaluate every hand on its board. Hands that collide with the board are replaced by a valid
        # one (eval7 needs distinct cards); they are masked out below anyway.
        stand_in = hands[self.valid.float().argmax(1)]  # [B, 2]
        h = torch.where(self.valid.unsqueeze(-1), hands.unsqueeze(0), stand_in.unsqueeze(1))  # [B, 1326, 2]
        cards = torch.cat([h, board.unsqueeze(1).expand(b, self.n_cards, 5)], dim=-1).reshape(-1, 7)
        if use_triton:
            from pokerjev.hands import eval7_triton

            strength = eval7_triton.evaluate(cards)
        else:
            strength = eval7.evaluate(cards)
        strength = strength.reshape(b, self.n_cards).long()

        self.r0 = self._ranges(ranges, 0)
        self.r1 = self._ranges(ranges, 1)

        compatible = ~((uses.float() @ uses.float().T) > 0)  # [1326, 1326]: no shared card
        weight = (compatible.unsqueeze(0) & self.valid.unsqueeze(2) & self.valid.unsqueeze(1)).to(dtype)
        z = torch.einsum("bi,bij,bj->b", self.r0, weight, self.r1)
        if bool((z <= 0).any()):
            raise ValueError("some subgame's two ranges have no compatible pair of hands")
        self.weight = weight / z[:, None, None]
        self.weighted_showdown = self.weight * torch.sign(strength.unsqueeze(2) - strength.unsqueeze(1)).to(dtype)

        tree = RiverTree(pot, stack, bet_fractions, allin, max_raises)
        self.root, self.decision_nodes = tree.root, tree.decision_nodes

    def _ranges(self, ranges, player) -> torch.Tensor:
        r = self.valid.to(self.dtype).clone()
        if ranges is None:
            return r
        index = {pair: i for i, pair in enumerate(ALL_HANDS)}
        for k, pair_ranges in enumerate(ranges):
            weights = pair_ranges[player]
            if weights is None:
                continue
            row = torch.zeros(self.n_cards, dtype=self.dtype)
            for text, w in weights.items():
                a, b = sorted((card_id(text[:2]), card_id(text[2:])))
                row[index[(a, b)]] = w
            r[k] = row.to(self.device) * self.valid[k]
        return r

    def initial_reach(self):
        return self.r0.clone(), self.r1.clone()

    def terminal_values(self, node, reach0: torch.Tensor, reach1: torch.Tensor):
        if node.folder >= 0:
            won0 = -node.contrib[0] if node.folder == 0 else node.contrib[1]
            m, scale = self.weight, won0
        else:
            m, scale = self.weighted_showdown, node.contrib[0]
        v0 = torch.bmm(m, reach1.unsqueeze(-1)).squeeze(-1)
        v1 = torch.bmm(m.transpose(1, 2), reach0.unsqueeze(-1)).squeeze(-1)
        return scale * v0, -scale * v1

    def per_pot(self, chips):
        return chips / self.pot
