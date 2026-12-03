"""Training examples for the language model on Leduc: a history against a hidden opponent, decisions to make, and
the exact value of every action at each decision.

The values are Phase 3's counterfactual action values (``opponents.train.best_responses``): what each action is worth
against this opponent, weighted by how likely the opponent and chance are to reach the decision, with best-response
play afterwards. They grade every possible answer exactly, so the reward needs no sampling of hands and no judge.
Maximizing ``sum_a pi(a) Q(a)`` given the history is the Bayes-optimal reply to the posterior over opponents, the
same target as the Phase 3 value objective.

Decisions are drawn uniformly over the (node, card) pairs where the actions' values differ for this opponent; the
values already carry each decision's weight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from pokerjev.opponents import population as pop
from pokerjev.opponents.model import query_tokens
from pokerjev.opponents.simulate import Hands, pack, play
from pokerjev.opponents.train import best_responses, by_code, equilibrium_tables


@dataclass
class Example:
    hands: Hands  # the played hands of the whole batch
    indices: List[int]  # this example's history: indices into ``hands``, oldest first
    queries: List[tuple]  # (decision node, card)
    values: torch.Tensor  # [Q, 3] by action code, in chips given the learner's card
    legal: torch.Tensor  # [Q, 3]


def sample_examples(episodes: int, max_hands: int, queries: int, generator: torch.Generator,
                    device="cpu") -> List[Example]:
    """``episodes`` opponents from the training distribution, each with a history of 0..``max_hands`` hands (played
    with the learner on the equilibrium, seats alternating) and ``queries`` decisions."""
    game = pop.game()
    styles = pop.sample_styles(episodes, generator)
    profiles = pop.profiles(styles.to(device))
    _, q_values = best_responses(game, profiles, device, with_values=True)
    coded = by_code(game, q_values) * game.n_cards  # [D, E, cards, 3]
    d = len(game.decision_nodes)
    legal_all = query_tokens(game, torch.arange(d, device=device), torch.zeros(d, dtype=torch.long, device=device))[1]
    lo = coded.masked_fill(~legal_all[:, None, None, :], float("inf")).amin(-1)
    hi = coded.masked_fill(~legal_all[:, None, None, :], float("-inf")).amax(-1)
    informative = (hi - lo > 1e-12).permute(1, 0, 2).reshape(episodes, -1)  # [E, D * cards]
    informative[informative.sum(1) == 0] = True

    k = max(max_hands, 1)
    sim = torch.Generator(device=device).manual_seed(int(torch.randint(1 << 62, (1,), generator=generator)))
    hands = play(game, pack(equilibrium_tables(device)), pack(profiles),
                 (torch.arange(k, device=device) % 2).repeat(episodes),
                 torch.arange(episodes, device=device).repeat_interleave(k), sim)
    lengths = torch.randint(0, max_hands + 1, (episodes,), generator=generator)
    pick = torch.multinomial(informative.double().cpu(), queries, replacement=True, generator=generator)
    out = []
    for e in range(episodes):
        nodes, cards = (pick[e] // game.n_cards).tolist(), (pick[e] % game.n_cards).tolist()
        values = coded[nodes, e, cards].float().cpu()
        out.append(Example(hands, list(range(e * k, e * k + int(lengths[e]))), list(zip(nodes, cards)), values,
                           legal_all[nodes].cpu()))
    return out
