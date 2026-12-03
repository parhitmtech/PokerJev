"""River spots grouped by board, in the shape the language-model losses take.

All spots on one board share the prompt prefix (rules, board, pot, stacks), so a batch is a set of boards, each with
its spots as queries. Values and the equilibrium's probabilities are padded to the readout's width (six options).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch

WIDTH = 6


@dataclass
class BoardExample:
    board: List[str]
    pot: int
    stack: int
    queries: List[tuple]  # (pot, stack, node, hand)
    values: torch.Tensor  # [Q, WIDTH], pots; 0 where illegal
    legal: torch.Tensor  # [Q, WIDTH]
    equilibrium: torch.Tensor  # [Q, WIDTH]
    on_path: torch.Tensor  # [Q] bool


def load(path: Path) -> List[BoardExample]:
    groups: Dict[tuple, list] = {}
    with open(path) as f:
        for line in f:
            s = json.loads(line)
            groups.setdefault((tuple(s["board"]), s["pot"], s["stack"]), []).append(s)
    out = []
    for (board, pot, stack), spots in groups.items():
        q = len(spots)
        values, legal, eq = torch.zeros(q, WIDTH), torch.zeros(q, WIDTH, dtype=torch.bool), torch.zeros(q, WIDTH)
        for i, s in enumerate(spots):
            n = len(s["values"])
            values[i, :n] = torch.tensor(s["values"])
            eq[i, :n] = torch.tensor(s["equilibrium"])
            legal[i, :n] = True
        out.append(BoardExample(list(board), pot, stack, [(pot, stack, s["node"], tuple(s["hand"])) for s in spots],
                                values, legal, eq, torch.tensor([s["on_path"] for s in spots])))
    return out


def sample(examples: List[BoardExample], boards: int, queries: int, rng: random.Random) -> List[BoardExample]:
    """``boards`` random boards, each with up to ``queries`` of its spots."""
    out = []
    for ex in rng.sample(examples, min(boards, len(examples))):
        idx = rng.sample(range(len(ex.queries)), min(queries, len(ex.queries)))
        out.append(BoardExample(ex.board, ex.pot, ex.stack, [ex.queries[i] for i in idx], ex.values[idx],
                                ex.legal[idx], ex.equilibrium[idx], ex.on_path[idx]))
    return out


def ev_loss(logp: torch.Tensor, ex: BoardExample) -> torch.Tensor:
    """Per spot: the best action's value minus the policy's expected value, in pots (0 is optimal)."""
    values, legal = ex.values.to(logp.device), ex.legal.to(logp.device)
    best = values.masked_fill(~legal, float("-inf")).amax(-1)
    return best - (logp.detach().exp() * values).sum(-1)
