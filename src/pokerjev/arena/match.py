"""Head-to-head evaluation with duplicate deals and confidence intervals.

**Duplicate format.** Each deal is played twice from the same shuffled deck with the seats swapped, so in the second
hand each agent receives exactly the cards and position its opponent had in the first. Card luck cancels within a
pair; what remains is the difference in decisions. This is the standard variance-reduction technique for poker
evaluation (the Annual Computer Poker Competition used it).

**Units.** Results are in big blinds per 100 hands (BB/100), the unit of the original resume claim; mbb/hand
(thousandths of a big blind per hand) is ``10 x BB/100``. The 95% interval is ``mean +- 1.96 * standard error``
over duplicate pairs, which are independent of each other.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import List

from pokerjev.agents.base import Agent
from pokerjev.engine.cards import Deck
from pokerjev.engine.game import PokerGame


@dataclass
class MatchResult:
    agent_a: str
    agent_b: str
    pairs: int
    hands: int
    seed: int
    bb100: float  # agent A's win rate, big blinds per 100 hands
    ci95: float  # half-width of the 95% confidence interval, same unit
    seconds: float
    a_sb_bb100: float = 0.0  # A's win rate when A was the small blind (dealer)
    a_bb_bb100: float = 0.0  # ... and when A was the big blind
    pair_results: List[float] = field(default_factory=list, repr=False)

    @property
    def significant(self) -> bool:
        return abs(self.bb100) > self.ci95

    def summary(self) -> str:
        return f"{self.agent_a} vs {self.agent_b}: {self.bb100:+.1f} +/- {self.ci95:.1f} BB/100 over {self.hands} hands"

    def to_dict(self, include_pairs: bool = False) -> dict:
        d = asdict(self)
        if not include_pairs:
            d.pop("pair_results")
        d["significant"] = self.significant
        return d


def play_hand(game: PokerGame, agents: List[Agent], dealer: int, deck: Deck, hand_seed: int, max_actions: int = 64):
    """Play one hand to completion. Returns each seat's profit in chips."""
    for i, agent in enumerate(agents):
        agent.reset(hand_seed * 2 + i)
    game.start_new_hand(dealer=dealer, deck=deck)
    for _ in range(max_actions):
        if game.is_hand_complete():
            break
        seat = game.current_player
        action, amount = agents[seat].act(game, seat)
        legal = game.get_legal_actions(seat)
        if action not in legal:
            raise RuntimeError(f"{agents[seat]} chose illegal {action}; legal: {legal}")
        game.step(action, amount)
    else:
        raise RuntimeError("hand did not finish")
    game.determine_winner()
    return [p.stack - p.starting_stack for p in game.players]


def play_pairs(a: Agent, b: Agent, pair_indices, seed: int = 0, progress: bool = False):
    """Play the given duplicate pairs. Returns (pair_results, A's results as small blind, A's results as big blind).

    Every hand's deck and agent seeds depend only on (seed, pair index), so the pairs can be split across processes
    in any way and the results are identical.
    """
    game = PokerGame(num_players=2, device="cpu")
    agents = [a, b]
    pair_results, as_sb, as_bb = [], [], []
    pair_indices = list(pair_indices)
    for n, k in enumerate(pair_indices, 1):
        deal_seed = seed * 1_000_003 + k
        # Hand 1: A is the dealer (small blind). Hand 2: same deck order, B is the dealer, so each seat's cards
        # follow the position: A now holds the cards B held, and vice versa.
        p1 = play_hand(game, agents, dealer=0, deck=Deck(random.Random(deal_seed)), hand_seed=2 * deal_seed)
        p2 = play_hand(game, agents, dealer=1, deck=Deck(random.Random(deal_seed)), hand_seed=2 * deal_seed + 1)
        as_sb.append(p1[0])
        as_bb.append(p2[0])
        pair_results.append((p1[0] + p2[0]) / 2)  # A's mean profit per hand over the pair
        if progress and n % max(1, len(pair_indices) // 10) == 0:
            print(f"  {n}/{len(pair_indices)} pairs  running {_bb100(pair_results, game.big_blind):+.1f} BB/100", flush=True)
    return pair_results, as_sb, as_bb


def summarize(a_name: str, b_name: str, seed: int, pair_results, as_sb, as_bb, seconds: float, bb: int = 10) -> MatchResult:
    n = len(pair_results)
    mean = sum(pair_results) / n
    var = sum((x - mean) ** 2 for x in pair_results) / (n - 1) if n > 1 else 0.0
    return MatchResult(
        agent_a=a_name,
        agent_b=b_name,
        pairs=n,
        hands=2 * n,
        seed=seed,
        bb100=mean / bb * 100,
        ci95=1.96 * math.sqrt(var / n) / bb * 100,
        seconds=seconds,
        a_sb_bb100=_bb100(as_sb, bb),
        a_bb_bb100=_bb100(as_bb, bb),
        pair_results=list(pair_results),
    )


def run_match(a: Agent, b: Agent, pairs: int = 1000, seed: int = 0, progress: bool = False) -> MatchResult:
    """Play ``pairs`` duplicate pairs (2 x pairs hands) in this process. A sits in seat 0; the button alternates."""
    start = time.perf_counter()
    results = play_pairs(a, b, range(pairs), seed, progress)
    return summarize(a.name, b.name, seed, *results, seconds=time.perf_counter() - start)


def _bb100(chips_per_hand: List[float], bb: int) -> float:
    return sum(chips_per_hand) / len(chips_per_hand) / bb * 100 if chips_per_hand else 0.0
