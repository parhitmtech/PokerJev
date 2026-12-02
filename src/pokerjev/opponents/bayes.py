"""The explicit-modelling baseline: exact Bayesian inference of the opponent's style, then the best reply to it.

The transformer has to learn opponent modelling from data. This baseline does it by hand, in three steps:

1. **Prior.** A uniform grid over the styles the transformer was trained on: aggression, looseness and bluffing at
   9 values each in [-2, 2], noise at 4 values in [0, 0.3]. That is 2,916 candidate styles.
2. **Posterior.** Every past hand's probability under each candidate, from the opponent's actions in it. When there
   was no showdown the opponent's card is unknown, so its probability is averaged over the cards it could have held.
   The learner's own actions do not depend on the opponent's style and drop out.
3. **Reply.** At each information set, the action with the highest posterior-weighted counterfactual value
   (``cfr.best_response_to_mixture``). Each candidate's values include its probability of the opponent's actions so
   far in the current hand, so the posterior keeps updating within the hand.

Against opponents drawn from the training distribution, this is close to the best any method can do from the same
history. Its only approximations are the grid and ignoring the last 0.01% of posterior mass. ``use_map=True``
gives a simpler variant: the best response to the single most likely style.
"""

from __future__ import annotations

from typing import List

import torch

from pokerjev.opponents import population as pop
from pokerjev.opponents.simulate import Hands
from pokerjev.solvers.cfr import best_response_policy, best_response_to_mixture
from pokerjev.solvers.limit_games import LimitGame


def grid_styles(steps: int = 9, noise_steps: int = 4) -> torch.Tensor:
    s = torch.linspace(-pop.LIMIT, pop.LIMIT, steps, dtype=torch.float64)
    e = torch.linspace(0.0, pop.NOISE, noise_steps, dtype=torch.float64)
    a, loose, b, n = torch.meshgrid(s, s, s, e, indexing="ij")
    return torch.stack([a, loose, b, n], -1).reshape(-1, 4)


class BayesOpponentModel:
    def __init__(self, styles: torch.Tensor | None = None, device="cpu", coverage: float = 0.9999,
                 top_k: int | None = None, use_map: bool = False):
        """``coverage``: the reply considers the fewest styles holding this much posterior mass (all 2,916 before
        any history). ``top_k`` optionally caps that number, trading accuracy for speed on a CPU."""
        self.coverage = coverage
        from pokerjev.opponents.train import by_code

        self.game: LimitGame = pop.game()
        self.device = torch.device(device)
        self.styles = (grid_styles() if styles is None else styles).to(self.device)
        self.profiles = pop.profiles(self.styles)  # per node [T, cards, actions]
        self.coded = by_code(self.game, self.profiles)  # [D, T, cards, 3]
        self.top_k, self.use_map = top_k, use_map

    # ------------------------------------------------------------------ inference

    def hand_log_likelihood(self, hands: Hands) -> torch.Tensor:
        """``[G, T]``: log-probability of each hand's opponent actions under each candidate style."""
        game, dev = self.game, self.device
        g = hands.cards.shape[0]
        ar = torch.arange(g, device=dev)
        opp = 1 - hands.learner_seat
        n_cards = game.n_cards
        # Which cards the opponent could hold, with equal probability: everything except the learner's card and,
        # if dealt, the board; only its actual card when it was shown.
        possible = torch.ones(g, n_cards, dtype=torch.bool, device=dev)
        possible[ar, hands.cards[ar, hands.learner_seat]] = False
        possible[ar[hands.board_dealt], hands.board[hands.board_dealt]] = False
        shown = torch.zeros_like(possible)
        shown[ar, hands.cards[ar, opp]] = True
        possible = torch.where(hands.showdown.unsqueeze(1), shown, possible)
        prior = possible.double() / possible.sum(1, keepdim=True)  # [G, cards]

        likelihood = torch.ones(g, self.styles.shape[0], n_cards, dtype=torch.float64, device=dev)  # [G, T, cards]
        for j in range(hands.actions.shape[1]):
            mine = (hands.actors[:, j] == opp) & (hands.actions[:, j] >= 0)
            if not bool(mine.any()):
                continue
            node = hands.decisions[mine, j]
            code = hands.actions[mine, j]
            p = self.coded[node, :, :, code]  # [m, T, cards] (advanced indexing moves the gathered dims first)
            likelihood[mine] *= p
        marginal = (likelihood * prior.unsqueeze(1)).sum(-1)  # [G, T]
        return torch.log(marginal.clamp_min(1e-300))

    def posterior(self, log_likelihood: torch.Tensor) -> torch.Tensor:
        """``[T]`` posterior from the summed log-likelihood of the hands seen (uniform prior)."""
        return torch.softmax(log_likelihood, dim=-1)

    # ------------------------------------------------------------------ acting

    def map_index(self, weights: torch.Tensor) -> int:
        """The most likely style; ties (a flat posterior, before any history) go to the one nearest the box centre."""
        centre = torch.tensor([0.0, 0.0, 0.0, pop.NOISE / 2], dtype=self.styles.dtype, device=self.device)
        distance = ((self.styles - centre) ** 2).sum(-1)
        top = weights >= weights.max() * (1 - 1e-9)
        return int(torch.where(top, -distance, float("-inf")).argmax())

    def kept_styles(self, weights: torch.Tensor) -> torch.Tensor:
        """Indices of the fewest styles covering ``coverage`` of the posterior mass (all of them when it is flat),
        capped at ``top_k`` if given."""
        order = torch.argsort(weights, descending=True)
        mass = torch.cumsum(weights[order], 0)
        k = int(torch.searchsorted(mass, torch.tensor(self.coverage, dtype=mass.dtype, device=mass.device))) + 1
        k = min(k, weights.shape[0], self.top_k or weights.shape[0])
        return order[:k]

    def policy(self, weights: torch.Tensor) -> List[torch.Tensor]:
        """The learner's tables for both seats, per node ``[cards, actions]``, against the posterior ``weights``."""
        game = self.game
        if self.use_map:
            t = self.map_index(weights)
            single = [p[t: t + 1] for p in self.profiles]
            br = {s: best_response_policy(game.batched(1, device=self.device), single, s)[0] for s in (0, 1)}
            return [br[node.player][i][0] for i, node in enumerate(game.decision_nodes)]
        keep = self.kept_styles(weights)
        w = weights[keep] / weights[keep].sum()
        sub = [p[keep] for p in self.profiles]
        bg = game.batched(keep.shape[0], device=self.device)
        choice = {s: best_response_to_mixture(bg, sub, w, s) for s in (0, 1)}
        return [choice[node.player][i] for i, node in enumerate(game.decision_nodes)]


def bayes_policy_fn(model: BayesOpponentModel, k: int):
    """``policy_at`` for ``train.evaluate_policies``: posterior after the first ``n`` hands of each history."""
    cache = {}

    def policy_at(history: Hands, context, n: int):
        if "cumulative" not in cache:
            e = history.cards.shape[0] // k
            ll = model.hand_log_likelihood(history).view(e, k, -1)  # [E, k, T]
            zero = torch.zeros_like(ll[:, :1])
            cache["cumulative"] = torch.cat([zero, ll.cumsum(1)], dim=1)  # [E, k + 1, T]: after 0..k hands
        cumulative = cache["cumulative"]
        tables = [model.policy(model.posterior(cumulative[i, n])) for i in range(cumulative.shape[0])]
        return [torch.stack([t[d] for t in tables]) for d in range(len(model.game.decision_nodes))]

    return policy_at
