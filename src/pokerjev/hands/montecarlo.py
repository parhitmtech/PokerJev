"""Seeded Monte Carlo equity against a uniformly random opponent hand, batched on the torch evaluator."""

from __future__ import annotations

from typing import Sequence, Tuple

import torch

from pokerjev.hands.evaluator_torch import HandEvaluatorGPU

Card = Tuple[int, int]  # (suit, rank)

_EVALUATORS: dict = {}


def _evaluator(device: torch.device) -> HandEvaluatorGPU:
    if device not in _EVALUATORS:
        _EVALUATORS[device] = HandEvaluatorGPU(device=device)
    return _EVALUATORS[device]


def strength_key(ranks: torch.Tensor, tiebreakers: torch.Tensor) -> torch.Tensor:
    """Collapse (category, 5 tiebreakers) into one integer so hands compare with < and ==."""
    key = ranks.long()
    for i in range(5):
        key = key * 13 + tiebreakers[:, i].long()
    return key


def equity_vs_random(
    hole: Sequence[Card],
    board: Sequence[Card],
    num_samples: int = 256,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> float:
    """P(win) + P(split)/2 for ``hole`` against a random hand, completing the board at random (no repeated cards)."""
    device = torch.device(device)
    used = {tuple(c) for c in hole} | {tuple(c) for c in board}
    unseen = torch.tensor([(s, r) for s in range(4) for r in range(13) if (s, r) not in used], device=device)
    need = 2 + (5 - len(board))
    order = torch.rand(num_samples, len(unseen), generator=generator, device=device).argsort(dim=1)[:, :need]
    draw = unseen[order]  # [n, need, 2]

    opp = draw[:, :2]
    known = torch.tensor(list(board), dtype=torch.long, device=device).reshape(1, len(board), 2).expand(num_samples, -1, -1)
    full_board = torch.cat([known, draw[:, 2:]], dim=1)
    mine = torch.tensor(list(hole), dtype=torch.long, device=device).reshape(1, 2, 2).expand(num_samples, -1, -1)

    ev = _evaluator(device)
    k_me = strength_key(*ev.evaluate_hands_batch(mine, full_board))
    k_op = strength_key(*ev.evaluate_hands_batch(opp, full_board))
    return ((k_me > k_op).float().sum() + 0.5 * (k_me == k_op).float().sum()).item() / num_samples
