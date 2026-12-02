"""The interface every player implements, from fixed baselines to learned policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

from pokerjev.engine.cards import Action
from pokerjev.engine.game import PokerGame


class Agent(ABC):
    """A heads-up player. ``act`` sees the whole engine but must only use what ``player_id`` can observe:
    its own hole cards, the board, the betting and the stacks (never the opponent's cards or the deck)."""

    name: str = "agent"

    def reset(self, seed: int) -> None:
        """Called before every hand with a hand-specific seed, so that stochastic agents are reproducible."""
        return None

    @abstractmethod
    def act(self, game: PokerGame, player_id: int) -> Tuple[Action, int]:
        """Return (action, raise_amount). ``raise_amount`` is the chips put in beyond the call; ignored unless RAISE."""

    def __repr__(self) -> str:
        return self.name


def to_call(game: PokerGame, player_id: int) -> int:
    return game.current_bet - game.players[player_id].current_bet


def observe(game: PokerGame, player_id: int):
    """The observing player's hole cards and the board, as (suit, rank) tuples."""
    hole = [(c.suit, c.rank) for c in game.players[player_id].hole_cards]
    board = [(c.suit, c.rank) for c in game.community_cards]
    return hole, board
