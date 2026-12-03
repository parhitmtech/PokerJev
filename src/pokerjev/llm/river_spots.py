"""River decision points ("spots") of PokerJev's hold'em, graded by the solver, for training and testing a language
model.

**One spot** is a decision on one board: the betting so far on the river, the player to act, and their two cards.
Its grade is the value of each legal action when *both players play the equilibrium afterwards* (CFR+ on the whole
subgame, Phase 2), as expected chips given that hand at that point, divided by the pot. At an exact equilibrium the
actions the equilibrium plays are all worth the same and the others are worth less, so a policy's *EV loss* at a
spot, ``max_a Q(a) - sum_a pi(a) Q(a)``, is what it gives up against an equilibrium opponent by deciding
differently there: the roadmap's "EV loss against equilibrium".

**Which spots.** Mostly the ones equilibrium play actually reaches, drawn with probability proportional to how often
they occur (chance, the player's own play and the opponent's together), plus a share drawn uniformly over hands at
every node the opponent can reach, so that the model also sees decisions the equilibrium avoids. Spots whose action
values are all equal teach nothing and are skipped.

**Values.** ``action_values`` returns counterfactual values: each action's value summed over the opponent's hands,
weighted by the chance of each pairing and by how likely the opponent is to have played to this point with that
hand. Dividing by the total of those weights (``mass``) gives the expected value given the hand, in chips.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import torch

from pokerjev.solvers.cfr import CFRPlus, exploitability
from pokerjev.solvers.limit_games import Node
from pokerjev.solvers.river import RANKS, SUITS
from pokerjev.solvers.river_batch import ALL_HANDS, RiverBatch


def _mass(game, reach0, reach1):
    """Counterfactual reach mass for each player's hands: the value of a fold that pays the player 1 chip."""
    fold = Node("terminal", "", contrib=(1, 1), folder=1)  # player 1 folds: player 0 wins contrib[1] = 1
    m0, _ = game.terminal_values(fold, reach0, reach1)
    fold = Node("terminal", "", contrib=(1, 1), folder=0)
    _, m1 = game.terminal_values(fold, reach0, reach1)
    return m0, m1


def action_values(game, strategies: List) -> Dict[int, dict]:
    """At every decision node, with both players following ``strategies``: the acting player's counterfactual action
    values ``q [..., hands, actions]``, their own reach ``[..., hands]`` and their counterfactual reach mass
    ``[..., hands]``. ``q / mass`` is each action's expected value given the hand, in chips."""
    out: Dict[int, dict] = {}

    def visit(node, r0, r1):
        if node.kind == "terminal":
            return game.terminal_values(node, r0, r1)
        p = node.player
        sigma = strategies[node.index]
        v0, v1 = 0 * r0, 0 * r1
        qs = []
        for k, a in enumerate(node.actions):
            c0, c1 = visit(node.children[a], r0 * sigma[..., k] if p == 0 else r0, r1 * sigma[..., k] if p == 1 else r1)
            qs.append(c0 if p == 0 else c1)
            if p == 0:
                v0, v1 = v0 + sigma[..., k] * c0, v1 + c1
            else:
                v0, v1 = v0 + c0, v1 + sigma[..., k] * c1
        m0, m1 = _mass(game, r0, r1)
        out[node.index] = {"q": torch.stack(qs, -1), "reach": (r0 if p == 0 else r1).clone(),
                           "mass": m0 if p == 0 else m1}
        return v0, v1

    r0, r1 = game.initial_reach()
    visit(game.root, r0, r1)
    return out


def random_boards(n: int, rng: random.Random) -> List[List[str]]:
    deck = [r + s for s in SUITS for r in RANKS]
    return [rng.sample(deck, 5) for _ in range(n)]


@dataclass
class Spot:
    board: List[str]
    pot: int
    stack: int
    node: int  # decision-node index in RiverTree(pot, stack)
    hand: tuple  # (card id, card id), card id as in solvers.river.card_id
    values: List[float]  # per action (node order): expected value given the hand, in pots
    equilibrium: List[float]  # the equilibrium's probabilities per action
    on_path: bool  # drawn from equilibrium play (else from the uniform share)
    meta: dict = field(default_factory=dict)


def solve_and_sample(boards: Sequence[Sequence[str]], pot: int, stack: int, iterations: int, spots_per_board: int,
                     rng: random.Random, device="cpu", dtype=torch.float32, off_path: float = 0.25,
                     min_spread: float = 1e-4) -> tuple:
    """Solve the boards together (both players holding every hand) and draw spots from each. Returns
    ``(spots, exploitability per board in pots)``."""
    game = RiverBatch(boards, pot, stack, device=device, dtype=dtype)
    solver = CFRPlus(game)
    solver.iterate(iterations)
    avg = solver.average()
    expl = torch.as_tensor(exploitability(game, avg)).reshape(-1).cpu() / pot
    table = action_values(game, avg)
    nodes = sorted(table)
    spots: List[Spot] = []
    gen = torch.Generator().manual_seed(rng.randrange(1 << 62))
    for b, board in enumerate(boards):
        on, off, info = [], [], []
        for i in nodes:
            t = table[i]
            mass = t["mass"][b].double().cpu()
            q = t["q"][b].double().cpu() / mass.clamp_min(1e-300)[:, None] / pot  # [hands, actions]
            spread = q.amax(-1) - q.amin(-1)
            ok = (mass > 1e-12) & game.valid[b].cpu() & (spread > min_spread)
            on.append(torch.where(ok, t["reach"][b].double().cpu() * mass, 0.0))
            off.append(torch.where(ok, 1.0, 0.0))
            info.append((i, q))
        on_w, off_w = torch.stack(on).flatten(), torch.stack(off).flatten()  # [nodes * hands]
        n_off = int(round(spots_per_board * off_path))
        draws = []
        if on_w.sum() > 0:
            draws += [(int(j), True) for j in torch.multinomial(on_w, spots_per_board - n_off, True, generator=gen)]
        if off_w.sum() > 0 and n_off:
            draws += [(int(j), False) for j in torch.multinomial(off_w, n_off, True, generator=gen)]
        hands = len(ALL_HANDS)
        for j, path in draws:
            k, h = divmod(j, hands)
            i, q = info[k]
            spots.append(Spot(list(board), pot, stack, i, ALL_HANDS[h], q[h].tolist(),
                              avg[i][b, h].double().cpu().tolist(), path))
    return spots, expl
