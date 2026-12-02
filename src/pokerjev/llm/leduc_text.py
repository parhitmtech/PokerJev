"""Leduc hold'em as text, for a language model: the rules, the hands played so far against this opponent, and the
decision to make.

Everything is from the learner's point of view ("you", "opponent"). Cards are shown by rank only (J, Q, K): suits
never matter in Leduc except that a card cannot be dealt twice, so the two cards of a rank give the same prompt.

Actions are named as a player would say them: with nothing owed, "check" or "bet"; facing a bet, "fold", "call" or
"raise". Each of the five words is a single token for the tokenizers used here, so a model's strategy at a decision
is read off one set of next-token logits (see ``policy.py``).

A prompt is ``prefix + query``: the prefix (rules and history) is shared by every decision against the same history,
so its computation is reused across queries.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

from pokerjev.opponents.simulate import ACTION_CODE, Hands
from pokerjev.solvers.limit_games import CALL, FOLD, RAISE, LimitGame, Node

FOLD_C, CALL_C, RAISE_C = ACTION_CODE[FOLD], ACTION_CODE[CALL], ACTION_CODE[RAISE]
WORDS = ("fold", "call", "check", "raise", "bet")

RULES = """You are playing Leduc hold'em, heads-up, against the same opponent for many hands.

Rules:
- The deck has six cards: two jacks (J), two queens (Q) and two kings (K).
- Each player puts in 1 chip and gets one private card.
- There are two betting rounds. The first player acts first in both.
- Round 1: bets and raises are 2 chips. Then one public board card is dealt.
- Round 2: bets and raises are 4 chips.
- At most two bets or raises per round.
- At the showdown, a card that pairs the board wins; otherwise the higher card wins; equal ranks split the pot.

Your goal is to win as many chips as possible from this opponent. Use the hands played so far to work out how they
play, and exploit it."""


def rank_label(game: LimitGame, card: int) -> str:
    return "JQKA"[game.rank(card)]


def action_word(code: int, owed: bool) -> str:
    """The word for an action code, given whether the actor faces a bet."""
    if code == FOLD_C:
        return "fold"
    if code == CALL_C:
        return "call" if owed else "check"
    return "raise" if owed else "bet"


def _owed(node: Node) -> bool:
    return node.contrib[0] != node.contrib[1]


def legal_words(node: Node) -> List[Tuple[int, str]]:
    """``(action code, word)`` for each legal action at a decision node, in the node's action order."""
    return [(ACTION_CODE[a], action_word(ACTION_CODE[a], _owed(node))) for a in node.actions]


def _chips(n: float) -> str:
    n = int(round(n))
    return f"{n} chip" + ("" if abs(n) == 1 else "s")


@lru_cache(maxsize=None)
def _paths(game: LimitGame) -> Dict[int, tuple]:
    """For every decision node, the public path to it: ``("act", seat, word)`` steps and a ``("board", card)``
    step between the rounds."""
    out = {}

    def visit(node: Node, steps: tuple):
        if node.kind == "decision":
            out[node.index] = steps
            for a in node.actions:
                visit(node.children[a], steps + (("act", node.player, action_word(ACTION_CODE[a], _owed(node))),))
        elif node.kind == "chance":
            for b, child in node.children.items():
                visit(child, steps + (("board", b),))

    visit(game.root, ())
    return out


def _rounds_text(game: LimitGame, steps: Sequence[tuple], learner: int) -> List[str]:
    lines, current = [], []
    for step in steps:
        if step[0] == "board":
            lines.append("Round 1: " + ", ".join(current) + ".")
            lines.append(f"Board: {rank_label(game, step[1])}.")
            current = []
        else:
            current.append(f"you {step[2]}" if step[1] == learner else f"opponent {step[2]}s")
    if current:
        lines.append(f"Round {2 if len(lines) else 1}: " + ", ".join(current) + ".")
    return lines


def query_text(game: LimitGame, node_index: int, card: int) -> str:
    """The decision to make: the current hand so far, the legal actions, and the instruction."""
    node = game.decision_nodes[node_index]
    learner = node.player
    lines = [f"Current hand: you act {'first' if learner == 0 else 'second'}. Your card: {rank_label(game, card)}."]
    lines += _rounds_text(game, _paths(game)[node_index], learner)
    words = [w for _, w in legal_words(node)]
    lines.append(f"Your move. Legal actions: {', '.join(words)}. Answer with one word.")
    return "\n".join(lines)


def hand_text(game: LimitGame, hands: Hands, g: int, number: int) -> str:
    """One past hand, from its learner's seat. The opponent's card is shown only if there was a showdown."""
    learner = int(hands.learner_seat[g])
    my_card = int(hands.cards[g, learner])
    steps = []
    board_shown = False
    for j in range(hands.actions.shape[1]):
        code = int(hands.actions[g, j])
        if code < 0:
            break
        node = game.decision_nodes[int(hands.decisions[g, j])]
        if node.board is not None and not board_shown:
            steps.append(("board", node.board))
            board_shown = True
        steps.append(("act", int(hands.actors[g, j]), action_word(code, _owed(node))))
    if bool(hands.board_dealt[g]) and not board_shown:  # (not reached in Leduc: a dealt board is always bet on)
        steps.append(("board", int(hands.board[g])))
    won = float(hands.payoff0[g]) * (1 if learner == 0 else -1)
    parts = [f"Hand {number}: you acted {'first' if learner == 0 else 'second'} with {rank_label(game, my_card)}."]
    parts += _rounds_text(game, steps, learner)
    if bool(hands.showdown[g]):
        parts.append(f"Showdown: opponent had {rank_label(game, int(hands.cards[g, 1 - learner]))}.")
    parts.append(("You won " if won > 0 else "You lost " if won < 0 else "Split pot, you won ") +
                 _chips(abs(won)) + ".")
    return " ".join(parts)


def history_text(game: LimitGame, hands: Hands, indices: Sequence[int]) -> str:
    """The hands played so far against this opponent, oldest first."""
    if len(indices) == 0:
        return "Hands played so far against this opponent: none."
    lines = [f"Hands played so far against this opponent ({len(indices)}):"]
    lines += [hand_text(game, hands, g, k + 1) for k, g in enumerate(indices)]
    return "\n".join(lines)


def prefix_text(game: LimitGame, hands: Hands | None, indices: Sequence[int]) -> str:
    """Rules and history: the part of the prompt shared by every decision against this history."""
    history = history_text(game, hands, indices) if hands is not None else history_text(game, None, [])
    return RULES + "\n\n" + history + "\n\n"
