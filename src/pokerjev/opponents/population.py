"""A population of Leduc opponents: the equilibrium, distorted by interpretable style parameters.

Every opponent is a full strategy profile (tables for both seats), so it can sit in either seat. Its style is four
numbers, applied to the equilibrium's action probabilities at every information set:

* **aggression** (a): raise logit + a. Positive raises more, negative raises less.
* **looseness** (l): fold logit - l. Positive folds less (calls lighter), negative folds more.
* **bluffing** (b): raise logit + b * (1 - strength), so it changes how often *weak* hands raise.
* **noise** (e): the result is mixed with uniformly random play, ``(1 - e) * p + e * uniform``.

``strength`` is the hand's showdown strength at that point, from 0 to 1. Before the board it is the card's rank:
J 0, Q 0.5, K 1. After the board a pair is 1 and an unpaired card is its rank scaled into 0 to 0.6.

Zero style is the equilibrium itself. Named archetypes (calling station, maniac, nit, over-bluffer, random) are
fixed points used for evaluation; training samples styles from a box around zero.

Everything is batched in torch: ``styles`` is ``[B, 4]`` and ``profiles`` returns, per decision node, a
``[B, 6 cards, actions]`` table.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from pokerjev.solvers.limit_games import FOLD, RAISE, LimitGame, leduc

DATA = Path(__file__).resolve().parent / "data" / "leduc_equilibrium.npz"
STYLE_NAMES = ("aggression", "looseness", "bluffing", "noise")

ARCHETYPES: Dict[str, tuple] = {
    "equilibrium": (0.0, 0.0, 0.0, 0.0),
    "calling-station": (-2.0, 3.0, -1.0, 0.0),
    "maniac": (3.0, 1.0, 2.0, 0.0),
    "nit": (-1.0, -3.0, -2.0, 0.0),
    "over-bluffer": (0.0, 0.0, 3.0, 0.0),
    "random": (0.0, 0.0, 0.0, 1.0),
}

# Training styles: aggression, looseness and bluffing uniform in [-LIMIT, LIMIT]; noise uniform in [0, NOISE].
LIMIT, NOISE = 2.0, 0.3


@lru_cache(maxsize=1)
def game() -> LimitGame:
    return leduc()


@lru_cache(maxsize=1)
def equilibrium() -> List[np.ndarray]:
    """The saved CFR+ equilibrium of Leduc (scripts/make_leduc_equilibrium.py), one table per decision node."""
    data = np.load(DATA)
    return [data[f"node{i}"] for i in range(len(game().decision_nodes))]


def strength(g: LimitGame, node) -> np.ndarray:
    """``[cards]``: the acting player's hand strength at ``node``, in [0, 1]."""
    rank = np.array([g.rank(c) for c in range(g.n_cards)], dtype=float)
    if node.board is None:
        return rank / (g.ranks - 1)
    paired = rank == g.rank(node.board)
    return np.where(paired, 1.0, 0.6 * rank / (g.ranks - 1))


def profiles(styles: torch.Tensor, device=None, dtype=torch.float64) -> List[torch.Tensor]:
    """Strategy profiles for a batch of styles ``[B, 4]``: one ``[B, cards, actions]`` table per decision node."""
    g = game()
    device = styles.device if device is None else torch.device(device)
    styles = styles.to(device=device, dtype=dtype)
    a, loose, b, e = (styles[:, i, None] for i in range(4))  # each [B, 1]
    out = []
    for node, eq in zip(g.decision_nodes, equilibrium()):
        p = torch.as_tensor(eq, dtype=dtype, device=device)  # [cards, actions]
        # Exact log-probabilities, so zero style is exactly the equilibrium; actions it never takes stay unused
        # unless noise adds them.
        logits = torch.log(p.clamp_min(1e-30)).unsqueeze(0).expand(styles.shape[0], -1, -1).clone()
        s = torch.as_tensor(strength(g, node), dtype=dtype, device=device).unsqueeze(0)  # [1, cards]
        for k, act in enumerate(node.actions):
            if act == RAISE:
                logits[..., k] += a + b * (1 - s)
            elif act == FOLD:
                logits[..., k] -= loose
        q = torch.softmax(logits, dim=-1)
        q = (1 - e.unsqueeze(-1)) * q + e.unsqueeze(-1) / len(node.actions)
        out.append(q)
    return out


def archetype_styles(names=None) -> torch.Tensor:
    names = list(ARCHETYPES) if names is None else list(names)
    return torch.tensor([ARCHETYPES[n] for n in names], dtype=torch.float64)


def sample_styles(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """``[n, 4]`` training styles, uniform in the box around the equilibrium."""
    u = torch.rand(n, 4, generator=generator, dtype=torch.float64)
    lo = torch.tensor([-LIMIT, -LIMIT, -LIMIT, 0.0], dtype=torch.float64)
    hi = torch.tensor([LIMIT, LIMIT, LIMIT, NOISE], dtype=torch.float64)
    return lo + u * (hi - lo)
