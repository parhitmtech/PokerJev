"""Fixed reference opponents. They never learn, so a win rate against them means the same thing in every run.

* ``RandomAgent`` - uniform over legal actions; the weakest sensible opponent.
* ``CallingStation`` - always checks or calls; punishes bluffs, pays off value bets.
* ``Maniac`` - raises whenever it can; punishes passive folding.
* ``EquityAgent`` - a tight-aggressive rule bot driven by Monte Carlo equity and pot odds; the strongest baseline.
* ``TierHeuristicAgent`` - the original project's hand-tier guidance, played on its own (no network).
"""

from __future__ import annotations

import random
from typing import Tuple

import torch

from pokerjev.agents.base import Agent, observe, to_call
from pokerjev.engine.cards import Action
from pokerjev.engine.game import PokerGame
from pokerjev.hands.montecarlo import equity_vs_random
from pokerjev.hands.strength import HandStrengthEvaluator

LEGACY_BET_SIZES = [10, 15, 20, 30, 40, 50, 75, 100, 150, 200]


class RandomAgent(Agent):
    name = "random"

    def __init__(self):
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def act(self, game: PokerGame, player_id: int) -> Tuple[Action, int]:
        action = self.rng.choice(game.get_legal_actions(player_id))
        return action, self.rng.choice(LEGACY_BET_SIZES)


class CallingStation(Agent):
    name = "calling-station"

    def act(self, game, player_id):
        return Action.CALL, 0


class Maniac(Agent):
    name = "maniac"

    def act(self, game, player_id):
        if Action.RAISE in game.get_legal_actions(player_id):
            return Action.RAISE, max(game.big_blind, game.pot)
        return Action.CALL, 0


class EquityAgent(Agent):
    """Raise strong hands for value, call when equity beats the pot odds, otherwise check or fold.

    Equity is estimated against a random hand, so the bot ignores what the opponent's betting says about its range:
    a deliberately simple, fully reproducible opponent, not a strong one.
    """

    name = "equity-tag"

    def __init__(self, raise_threshold: float = 0.68, call_margin: float = 0.03, samples: int = 256):
        self.raise_threshold = raise_threshold
        self.call_margin = call_margin
        self.samples = samples
        self.gen = torch.Generator().manual_seed(0)

    def reset(self, seed: int) -> None:
        self.gen = torch.Generator().manual_seed(seed)

    def act(self, game, player_id):
        hole, board = observe(game, player_id)
        equity = equity_vs_random(hole, board, self.samples, generator=self.gen)
        owed = to_call(game, player_id)
        legal = game.get_legal_actions(player_id)

        if equity >= self.raise_threshold and Action.RAISE in legal:
            return Action.RAISE, max(game.big_blind, game.pot)
        if owed == 0:
            return Action.CALL, 0
        pot_odds = owed / (game.pot + owed)
        if equity >= pot_odds + self.call_margin:
            return Action.CALL, 0
        return Action.FOLD, 0


class TierHeuristicAgent(Agent):
    """Samples from ``HandStrengthEvaluator.get_tier_guidance`` alone: the hand-tier prior the legacy agent blended in.

    Measuring it separately shows how much of the legacy agent's play comes from the network and how much from the
    hand-written prior.
    """

    name = "tier-heuristic"

    def __init__(self):
        self.rng = random.Random(0)

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def act(self, game, player_id):
        tier, _ = game.get_hand_tier(player_id)
        guidance = HandStrengthEvaluator.get_tier_guidance(tier, game.get_legal_actions(player_id))
        actions, weights = zip(*guidance.items())
        action = self.rng.choices(actions, weights=weights)[0]
        return action, self.rng.choice(LEGACY_BET_SIZES)
