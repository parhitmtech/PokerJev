"""Ask a trained language model for a poker decision: ``LLMPlayer.decide(state, history)``.

The two games Phase 4 trained on:

- **Leduc** against an unknown opponent (4a): the current hand (``LeducState``) and the hands played so far against
  this opponent (``LeducHand``).
- **Hold'em river decisions** (4b): the board, the pot, the stacks, your hand and the river betting so far
  (``RiverState``).

Everything is given as a player would say it: cards as "K" (Leduc) or "Ah" (hold'em), actions as "check", "bet",
"call 50", "raise to 150". The state is checked against the game's rules, turned into exactly the prompt the model was
trained on (the same functions build it), and the answer is read exactly: the model's probability for each legal
action, from one set of next-token logits (docs/PHASE4_REPORT.md, "Reading the policy exactly"). ``decide`` samples
from those probabilities, which is the strategy that was evaluated, or takes the most likely one.

    player = LLMPlayer.from_pretrained("path/or/hub-id/of/the/adapter")
    player.decide(RiverState(board="Ks 9d 5h 2c 2s", hand="Ac Kd", pot=100, stack=400, actions=["check", "bet 50"]))
    # Decision(action='call 50', probabilities={'fold': ..., 'call 50': ..., 'raise to 150': ..., ...})
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from pokerjev.llm.leduc_text import legal_words
from pokerjev.opponents.simulate import Hands
from pokerjev.solvers.limit_games import LimitGame, Node, leduc

Cards = Union[str, Sequence[str]]

# ---------------------------------------------------------------------------------------------------- the states


@dataclass
class LeducState:
    """A Leduc decision: your card, whether you act first, this hand's actions so far (both players', in order, both
    rounds) and the board card once it is dealt."""

    card: str
    acts_first: bool
    actions: Sequence[str] = ()
    board: Optional[str] = None


@dataclass
class LeducHand:
    """A finished hand against this opponent, from your seat: your card, whether you acted first, every action of
    the hand (both players', in order), the board if the hand reached the second round, and the opponent's card if
    there was a showdown. The chips won or lost follow from these."""

    card: str
    acts_first: bool
    actions: Sequence[str]
    board: Optional[str] = None
    opponent_card: Optional[str] = None


@dataclass
class RiverState:
    """A hold'em river decision: the five board cards, your two cards, the pot at the start of the river (both
    players put in half), the chips each player has behind, and the river actions so far (both players', in order).
    Bets come from the menu the model was trained with (half pot, pot, all-in); an action is written as its option
    is ("bet 50", "raise to 150", "raise to 400 (all-in)", with or without the "(all-in)")."""

    board: Cards
    hand: Cards
    pot: int
    stack: int
    actions: Sequence[str] = ()


@dataclass
class Decision:
    """The action chosen, and the model's probability for every legal action (in the game's order)."""

    action: str
    probabilities: Dict[str, float]


# ---------------------------------------------------------------------------------------------------- Leduc


def _deal(game: LimitGame, ranks: Sequence[Optional[str]]) -> List[Optional[int]]:
    """Card indices for rank labels (None stays None), giving cards of the same rank different suits. Suits never
    show in the prompt, so which suit each gets does not matter."""
    used: Dict[int, int] = {}
    out = []
    for label in ranks:
        if label is None:
            out.append(None)
            continue
        if label not in ("J", "Q", "K"):
            raise ValueError(f"a Leduc card is J, Q or K, not {label!r}")
        r = "JQK".index(label)
        k = used.get(r, 0)
        if k >= game.suits:
            raise ValueError(f"Leduc has only {game.suits} cards of rank {label}")
        used[r] = k + 1
        out.append(r * game.suits + k)
    return out


def _leduc_walk(game: LimitGame, actions: Sequence[str], board: Optional[int]) -> Tuple[Node, List[Tuple[Node, int]]]:
    """The node after ``actions`` (dealing ``board`` when the first round ends), and each action's node and code."""
    node, path, dealt = game.root, [], False
    for k, word in enumerate(actions):
        if node.kind == "chance":
            if board is None:
                raise ValueError(f"the first round ends before action {k + 1} ({word!r}): give the board card")
            node, dealt = node.children[board], True
        if node.kind != "decision":
            raise ValueError(f"the hand is over before action {k + 1} ({word!r})")
        moves = {w: (a, code) for a, (code, w) in zip(node.actions, legal_words(node))}
        if word not in moves:
            raise ValueError(f"action {k + 1}: {word!r} is not legal here; legal: {', '.join(moves)}")
        a, code = moves[word]
        path.append((node, code))
        node = node.children[a]
    if node.kind == "chance" and board is not None:
        node, dealt = node.children[board], True
    if board is not None and not dealt:
        raise ValueError("a board card was given, but the hand did not reach the second round")
    return node, path


def leduc_query(game: LimitGame, state: LeducState) -> Tuple[int, int]:
    """``(decision node, card)``, as ``LeducLLM`` reads it, for a Leduc state; checks that it is your turn."""
    card, board = _deal(game, [state.card, state.board])
    node, _ = _leduc_walk(game, state.actions, board)
    if node.kind == "chance":
        raise ValueError("the first round is over: give the board card")
    if node.kind != "decision":
        raise ValueError("the hand is over")
    if node.player != (0 if state.acts_first else 1):
        raise ValueError("it is the opponent's turn")
    return node.index, card


def leduc_hands(game: LimitGame, hands: Sequence[LeducHand]) -> Hands:
    """Past hands as the ``Hands`` batch the training prompts were made from, so ``leduc_text.prefix_text`` writes
    them exactly as in training."""
    g, width = len(hands), 8
    out = Hands(
        cards=torch.zeros(g, 2, dtype=torch.long), board=torch.zeros(g, dtype=torch.long),
        board_dealt=torch.zeros(g, dtype=torch.bool), actions=torch.full((g, width), -1, dtype=torch.long),
        actors=torch.full((g, width), -1, dtype=torch.long), decisions=torch.full((g, width), -1, dtype=torch.long),
        showdown=torch.zeros(g, dtype=torch.bool), payoff0=torch.zeros(g), learner_seat=torch.zeros(g, dtype=torch.long),
        episode=torch.zeros(g, dtype=torch.long))
    for i, h in enumerate(hands):
        me = 0 if h.acts_first else 1
        mine, board, theirs = _deal(game, [h.card, h.board, h.opponent_card])
        node, path = _leduc_walk(game, h.actions, board)
        if node.kind != "terminal":
            raise ValueError(f"past hand {i + 1} is not finished")
        if node.folder < 0 and theirs is None:
            raise ValueError(f"past hand {i + 1} ended in a showdown: give the opponent's card")
        if node.folder >= 0 and theirs is not None:
            raise ValueError(f"past hand {i + 1} ended in a fold, so the opponent's card was not shown")
        if node.folder >= 0:  # the folder loses what they put in
            payoff0 = -node.contrib[0] if node.folder == 0 else node.contrib[1]
        else:
            cards = {me: mine, 1 - me: theirs}
            s = [100 if board is not None and game.rank(cards[p]) == game.rank(board) else game.rank(cards[p])
                 for p in (0, 1)]
            payoff0 = node.contrib[1] if s[0] > s[1] else -node.contrib[0] if s[0] < s[1] else 0
        out.cards[i, me] = mine
        out.cards[i, 1 - me] = theirs if theirs is not None else -1
        out.board[i] = board if board is not None else 0
        out.board_dealt[i] = board is not None
        for j, (n, code) in enumerate(path):
            out.actions[i, j], out.actors[i, j], out.decisions[i, j] = code, n.player, n.index
        out.showdown[i] = node.folder < 0
        out.payoff0[i] = float(payoff0)
        out.learner_seat[i] = me
    return out


# ---------------------------------------------------------------------------------------------------- the river


def _cards(cards: Cards) -> List[str]:
    return cards.split() if isinstance(cards, str) else list(cards)


def river_query(state: RiverState) -> Tuple[List[str], Tuple[int, int, int, Tuple[int, int]]]:
    """The board and ``(pot, stack, decision node, hand)``, as ``RiverLLM`` reads it, for a river state."""
    from pokerjev.llm.river_text import options, tree
    from pokerjev.solvers.river import RANKS, SUITS, card_id

    board, hand = _cards(state.board), _cards(state.hand)
    if len(board) != 5 or len(hand) != 2:
        raise ValueError(f"the river needs 5 board cards and a 2-card hand, not {len(board)} and {len(hand)}")
    for c in board + hand:
        if len(c) != 2 or c[0] not in RANKS or c[1] not in SUITS:
            raise ValueError(f"a card is a rank ({RANKS}) and a suit ({SUITS}), like 'Ah', not {c!r}")
    if len(set(board + hand)) != 7:
        raise ValueError("a card appears twice")
    if state.pot <= 0 or state.pot % 2 or state.stack <= 0:
        raise ValueError("the pot must be positive and even (half from each player), and the stack positive")
    t = tree(state.pot, state.stack)
    node = t.root
    for k, text in enumerate(state.actions):
        if node.kind != "decision":
            raise ValueError(f"the hand is over before action {k + 1} ({text!r})")
        shown = {opt: a for (_, opt), a in zip(options(state.pot, state.stack, node.index), node.actions)}
        moves = {**{opt.replace(" (all-in)", ""): a for opt, a in shown.items()}, **shown}
        if text not in moves:
            raise ValueError(f"action {k + 1}: {text!r} is not an option here; options: {', '.join(shown)}")
        node = node.children[moves[text]]
    if node.kind != "decision":
        raise ValueError("the hand is over")
    return board, (state.pot, state.stack, node.index, (card_id(hand[0]), card_id(hand[1])))


# ---------------------------------------------------------------------------------------------------- the player


class LLMPlayer:
    """A causal language model (with its LoRA adapter) as a poker player. ``codec`` turns prompt text into token ids
    (``policy.ChatCodec`` for a real model); ``temperature`` is the one the adapter was trained at."""

    def __init__(self, model, codec, temperature: float = 1.0):
        self.model, self.codec, self.temperature = model, codec, temperature
        self.game = leduc()
        self._leduc = self._river = self._fast = None

    def enable_fast(self, lengths: Sequence[int] = (64, 128, 256), compile: bool = True) -> None:
        """River decisions as one forward pass each after the rules, computed once, replayed as a CUDA graph
        (``llm.fast``). For a GPU, with fixed weights."""
        from pokerjev.llm.fast import FastDecisions
        from pokerjev.llm.river_text import RULES

        self._fast = FastDecisions(self._river_llm(), self.codec.prefix_ids(RULES + "\n\n"), lengths, compile)

    @classmethod
    def from_pretrained(cls, adapter: Union[str, Path], base_model: Optional[str] = None, device=None,
                        temperature: Optional[float] = None, merge: bool = True, fast: bool = False) -> "LLMPlayer":
        """Load a base model and a LoRA adapter (a local folder or a Hugging Face Hub id). The base model and the
        temperature come from the adapter's files (adapter_config.json, temperature.json) unless given. With
        ``merge`` (the default) the adapter is folded into the weights: the same strategy (to bfloat16 rounding),
        1.8x faster per decision on an A100 (docs/PHASE4_REPORT.md, "What it costs to run"). ``fast`` (on a GPU)
        calls ``enable_fast``: compiling takes a minute or two the first time each prompt length is met."""
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from pokerjev.llm.policy import ChatCodec

        adapter = str(adapter)
        base_model = base_model or PeftConfig.from_pretrained(adapter).base_model_name_or_path
        if temperature is None:
            temperature = _saved_temperature(adapter)
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        base = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, use_kernels=False).to(device)
        model = PeftModel.from_pretrained(base, adapter).eval()
        if merge:
            model = model.merge_and_unload()
        player = cls(model, ChatCodec(tokenizer), temperature)
        if fast and device.type == "cuda":
            player.enable_fast()
        return player

    def _leduc_llm(self):
        from pokerjev.llm.policy import LeducLLM

        if self._leduc is None:
            self._leduc = LeducLLM(self.model, self.codec, self.game)
        self._leduc.temperature = self.temperature
        return self._leduc

    def _river_llm(self):
        from pokerjev.llm.policy import RiverLLM

        if self._river is None:
            self._river = RiverLLM(self.model, self.codec)
        self._river.temperature = self.temperature
        return self._river

    @torch.no_grad()
    def probabilities(self, state: Union[LeducState, RiverState], history: Sequence[LeducHand] = ()) -> Dict[str, float]:
        """The model's probability for each legal action, in the game's order."""
        if isinstance(state, LeducState):
            node, card = leduc_query(self.game, state)
            past = leduc_hands(self.game, history) if history else None
            llm = self._leduc_llm()
            prefix = llm.prefix_ids(past, range(len(history)))
            p = llm.log_policy(prefix, [(node, card)])[0].exp()
            return {w: float(p[code]) for code, w in legal_words(self.game.decision_nodes[node])}
        if isinstance(state, RiverState):
            from pokerjev.llm.river_text import options, prefix_text

            if history:
                raise ValueError("river decisions take no history: the model was trained on single spots")
            board, query = river_query(state)
            llm = self._river_llm()
            prefix = self.codec.prefix_ids(prefix_text(board, state.pot, state.stack))
            p = (self._fast.log_policy(prefix, query) if self._fast else llm.log_policy(prefix, [query])[0]).exp()
            return {text: float(p[k]) for k, (_, text) in enumerate(options(state.pot, state.stack, query[2]))}
        raise TypeError(f"a state is a LeducState or a RiverState, not {type(state).__name__}")

    def decide(self, state: Union[LeducState, RiverState], history: Sequence[LeducHand] = (), greedy: bool = False,
               rng: Optional[random.Random] = None) -> Decision:
        """An action: sampled from the model's probabilities (the strategy that was evaluated), or with ``greedy``
        the most likely one."""
        probs = self.probabilities(state, history)
        if greedy:
            action = max(probs, key=probs.get)
        else:
            action = (rng or random).choices(list(probs), weights=list(probs.values()))[0]
        return Decision(action, probs)


def _saved_temperature(adapter: str) -> float:
    local = Path(adapter) / "temperature.json"
    if local.exists():
        return json.loads(local.read_text())["temperature"]
    if Path(adapter).exists():
        raise ValueError(f"{adapter} has no temperature.json: pass the temperature the adapter was trained at")
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(adapter, "temperature.json")).read_text())["temperature"]
