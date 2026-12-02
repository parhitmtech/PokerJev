import random
import numpy as np
from enum import Enum
from typing import List

class Action(Enum):
    FOLD = 0
    CALL = 1
    RAISE = 2

class Card:
    def __init__(self, suit: int, rank: int):
        self.suit = suit  # 0-3 (clubs, diamonds, hearts, spades)
        self.rank = rank  # 0-12 (2-A)

    def __str__(self):
        ranks = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
        suits = ['♣', '♦', '♥', '♠']
        return f"{ranks[self.rank]}{suits[self.suit]}"
    
    def __repr__(self):
        return str(self)
    
    def to_vector(self):
        """Convert card to one-hot encoding"""
        vector = np.zeros(52)
        vector[self.suit * 13 + self.rank] = 1
        return vector

class Deck:
    def __init__(self, rng: random.Random = None):
        """A shuffled 52-card deck. Pass a seeded ``random.Random`` to make the deal reproducible."""
        self.cards = [Card(suit, rank) for suit in range(4) for rank in range(13)]
        self.rng = rng
        self.shuffle()

    def shuffle(self):
        (self.rng or random).shuffle(self.cards)

    def deal_card(self) -> Card:
        return self.cards.pop()

class Player:
    def __init__(self, player_id: int, stack: int = 1000):
        self.player_id = player_id
        self.starting_stack = stack
        self.stack = stack
        self.hole_cards = []
        self.current_bet = 0
        self.total_bet_this_hand = 0
        self.is_folded = False
        self.is_all_in = False

    def reset_for_new_hand(self):
        self.hole_cards = []
        self.current_bet = 0
        self.total_bet_this_hand = 0
        self.is_folded = False
        self.is_all_in = False

    def __str__(self):
        return f"Player {self.player_id}: Stack=${self.stack}, Cards={self.hole_cards}"