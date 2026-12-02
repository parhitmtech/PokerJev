import random

from pokerlab.engine.cards import Card, Deck

RANKS = "23456789TJQKA"
SUITS = "cdhs"


def c(text: str):
    """'As' -> (3, 12). Suits c d h s = 0 1 2 3, ranks 2..A = 0..12."""
    return (SUITS.index(text[1]), RANKS.index(text[0]))


def cards(text: str):
    return [c(t) for t in text.split()]


def stacked_deck(sb_hole: str, bb_hole: str, board: str) -> Deck:
    """A deck that deals these cards heads-up: big blind first, then small blind (alternating), then the board."""
    sb, bb = cards(sb_hole), cards(bb_hole)
    order = [bb[0], sb[0], bb[1], sb[1]] + cards(board)
    used = set(order)
    rest = [(s, r) for s in range(4) for r in range(13) if (s, r) not in used]
    deck = Deck(random.Random(0))
    # Deck.deal_card pops from the end, so the first card to be dealt goes last.
    deck.cards = [Card(s, r) for s, r in rest] + [Card(s, r) for s, r in reversed(order)]
    return deck
