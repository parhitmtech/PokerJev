"""River spots as text, for a language model.

The prompt is ``prefix + query``. The prefix holds the rules and the situation shared by every hand on one board (the
board, the pot, the stacks); the query holds the player's hand, the betting so far on the river, and the options.
Options are lettered (A, B, ...) because one decision can offer several bet sizes; each letter is one token, so the
model's strategy at the spot is read off one set of next-token logits, as on Leduc.

Amounts are in chips. A bet or raise is described by the total the player will have bet on the river ("raise to
150"), as players say it; the tree stores how much it adds on top of the call.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

from pokerjev.solvers.limit_games import CALL, FOLD, Node
from pokerjev.solvers.river import RiverTree, card_text

LETTERS = "ABCDEF"

RULES = """You are playing heads-up no-limit Texas hold'em. It is the river: all five board cards are out, and this is
the last betting round.

- The player who acts first on the river is the big blind (out of position); the other player is the dealer.
- Bets and raises are offered at a few sizes; there are at most two bets or raises on the river.
- If nobody folds, the best five-card hand from each player's two cards and the board wins the pot.

Your goal is to win as many chips as possible on average. Choose one of the options by its letter."""


@lru_cache(maxsize=None)
def tree(pot: int, stack: int) -> RiverTree:
    return RiverTree(pot, stack)


def option_text(node: Node, action: str, half: int) -> str:
    """One action at a node, from the actor's point of view. ``half`` is what each player put in before the river."""
    owed = max(node.contrib) - node.contrib[node.player]
    if action == FOLD:
        return "fold"
    if action == CALL:
        return f"call {owed}" if owed else "check"
    after = max(node.contrib) + int(action[1:])  # the actor's total contribution after the bet or raise
    word = "raise to" if owed else "bet"
    return f"{word} {after - half}"


def _all_in(t: RiverTree, node: Node, action: str) -> bool:
    if action in (FOLD, CALL):
        return False
    after = max(node.contrib) + int(action[1:])
    return after == t.pot // 2 + t.stack


@lru_cache(maxsize=None)
def _paths(pot: int, stack: int) -> Dict[int, tuple]:
    """Per decision node: the river actions before it, as ``(player, text)``."""
    t = tree(pot, stack)
    half = pot // 2
    out = {}

    def visit(node, steps):
        if node.kind != "decision":
            return
        out[node.index] = steps
        for a in node.actions:
            text = option_text(node, a, half) + (" (all-in)" if _all_in(t, node, a) else "")
            visit(node.children[a], steps + ((node.player, text),))

    visit(t.root, ())
    return out


def prefix_text(board: Sequence[str], pot: int, stack: int) -> str:
    return (RULES + "\n\n" + f"Board: {' '.join(board)}.\n"
            f"Pot: {pot} chips ({pot // 2} from each player). Each player has {stack} chips behind.\n\n")


def options(pot: int, stack: int, node_index: int) -> List[Tuple[str, str]]:
    """``(letter, text)`` for each action at the node, in the node's action order."""
    t = tree(pot, stack)
    node = t.decision_nodes[node_index]
    return [(LETTERS[k], option_text(node, a, pot // 2) + (" (all-in)" if _all_in(t, node, a) else ""))
            for k, a in enumerate(node.actions)]


def hand_label(hand: Sequence[int]) -> str:
    a, b = sorted(hand, key=lambda c: (c % 13, c // 13), reverse=True)
    return f"{card_text(a)} {card_text(b)}"


def query_text(pot: int, stack: int, node_index: int, hand: Sequence[int]) -> str:
    t = tree(pot, stack)
    node = t.decision_nodes[node_index]
    me = node.player
    lines = [f"Your hand: {hand_label(hand)}. You are the {'big blind, first to act' if me == 0 else 'dealer, second to act'}."]
    steps = _paths(pot, stack)[node_index]
    if steps:
        lines.append("River so far: " + ", ".join(
            f"you {text}" if p == me else f"opponent {_third_person(text)}" for p, text in steps) + ".")
    else:
        lines.append("River so far: no action yet.")
    lines.append("Options:")
    lines += [f"{letter}) {text}" for letter, text in options(pot, stack, node_index)]
    lines.append("Answer with the letter only.")
    return "\n".join(lines)


def _third_person(text: str) -> str:
    verb, _, rest = text.partition(" ")
    verb = {"raise": "raises", "bet": "bets", "call": "calls", "check": "checks", "fold": "folds"}[verb]
    return f"{verb} {rest}".strip()
