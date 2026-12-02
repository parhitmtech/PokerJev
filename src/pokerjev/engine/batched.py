"""The heads-up engine as tensor operations: N independent hands advanced together, on any device.

The rules are exactly ``PokerGame``'s (a differential test plays thousands of random hands on both and requires
identical state after every action). The game: blinds 5/10, equal stacks reset each hand, at most two raises per
betting round, a raise of any amount on top of the call, the dealer is the small blind and acts first pre-flop,
the big blind acts first afterwards, all-in hands run the board out, unmatched chips are returned.

Every hand is a row. ``step`` applies one action in every unfinished hand at once; hands that are finished are left
alone, so a batch simply runs until ``done.all()``. There is no Python-level per-hand work, so the cost of a step
is a fixed number of kernel launches regardless of the batch size.

Seats are 0 and 1. Cards are ids ``suit * 13 + rank``. A deck is a ``[N, 52]`` permutation in deal order: hole
cards alternate starting with the big blind (``d[0]``, ``d[2]`` to the big blind; ``d[1]``, ``d[3]`` to the
dealer), then the board ``d[4:9]``, as ``PokerGame`` deals them.
"""

from __future__ import annotations

import torch

from pokerjev.hands import eval7

FOLD, CALL, RAISE = 0, 1, 2
SHOWDOWN = 4  # street value of a finished hand


class BatchedHoldem:
    def __init__(
        self,
        n: int,
        device: torch.device | str = "cpu",
        small_blind: int = 5,
        big_blind: int = 10,
        stack: int = 1000,
        max_raises: int = 2,
        evaluator=None,
    ):
        self.n = n
        self.device = torch.device(device)
        self.small_blind, self.big_blind, self.start_stack, self.max_raises = small_blind, big_blind, stack, max_raises
        self.evaluate = evaluator or eval7.evaluate
        self.ar = torch.arange(n, device=self.device)

    # ------------------------------------------------------------------ setup

    def reset(self, decks: torch.Tensor, dealer: torch.Tensor | int = 0, stacks: torch.Tensor | None = None):
        """Deal new hands. ``stacks`` (``[N, 2]``) overrides the equal starting stacks, e.g. to test side pots."""
        n, dev = self.n, self.device
        decks = decks.to(dev).long()
        dealer = torch.as_tensor(dealer, device=dev).long().expand(n).clone()
        bb = 1 - dealer
        self.dealer = dealer

        self.hole = torch.empty(n, 2, 2, dtype=torch.long, device=dev)
        self.hole[self.ar, bb] = torch.stack([decks[:, 0], decks[:, 2]], 1)
        self.hole[self.ar, dealer] = torch.stack([decks[:, 1], decks[:, 3]], 1)
        self.board = decks[:, 4:9].clone()

        if stacks is None:
            self.stack = torch.full((n, 2), self.start_stack, dtype=torch.long, device=dev)
        else:
            self.stack = stacks.to(dev).long().clone()
        self.initial_stack = self.stack.clone()
        self.bet = torch.zeros(n, 2, dtype=torch.long, device=dev)  # chips in this betting round
        self.contrib = torch.zeros(n, 2, dtype=torch.long, device=dev)  # chips in this hand
        self.folded = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.allin = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.acted = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.raises = torch.zeros(n, dtype=torch.long, device=dev)
        self.street = torch.zeros(n, dtype=torch.long, device=dev)
        self._post(dealer, self.small_blind)
        self._post(bb, self.big_blind)
        self.to_act = dealer.clone()

        # A blind can put a short stack all-in. Then nobody acts unless the one player left who can act still owes
        # chips (calls or folds); otherwise the board runs out.
        can = ~self.allin
        lone = can.sum(1) == 1
        lone_seat = torch.where(can[:, 0], 0, 1)
        lone_owes = self.current_bet > self.bet[self.ar, lone_seat]
        self.to_act = torch.where(lone & lone_owes, lone_seat, self.to_act)
        self.street = torch.where((can.sum(1) == 0) | (lone & ~lone_owes), SHOWDOWN, self.street)
        return self

    def _post(self, seat, amount):
        pay = torch.minimum(self.stack[self.ar, seat], torch.full_like(seat, amount))
        self._put_in(seat, pay, torch.ones_like(seat, dtype=torch.bool))

    def _put_in(self, seat, pay, where):
        pay = torch.where(where, pay, 0)
        self.stack[self.ar, seat] -= pay
        self.bet[self.ar, seat] += pay
        self.contrib[self.ar, seat] += pay
        self.allin[self.ar, seat] |= where & (self.stack[self.ar, seat] == 0)

    # ------------------------------------------------------------------ queries

    @property
    def done(self) -> torch.Tensor:
        return self.street >= SHOWDOWN

    @property
    def current_bet(self) -> torch.Tensor:
        return self.bet.max(1).values

    def owed(self) -> torch.Tensor:
        return self.current_bet - self.bet[self.ar, self.to_act]

    def legal(self) -> torch.Tensor:
        """``[N, 3]`` bool: fold, call (check) and raise for the player to act. All False in finished hands."""
        live = ~self.done
        can_raise = live & (self.raises < self.max_raises) & (self.stack[self.ar, self.to_act] > self.owed())
        return torch.stack([live, live, can_raise], 1)

    def board_cards_visible(self) -> torch.Tensor:
        """How many board cards each hand shows: 0, 3, 4 or 5."""
        return torch.tensor([0, 3, 4, 5, 5], device=self.device)[self.street]

    # ------------------------------------------------------------------ dynamics

    def step(self, action: torch.Tensor, amount: torch.Tensor | None = None) -> None:
        """Apply ``action[i]`` (FOLD/CALL/RAISE) with ``amount[i]`` raise chips in every unfinished hand ``i``."""
        action = action.to(self.device).long()
        amount = torch.zeros_like(action) if amount is None else amount.to(self.device).long()
        live = ~self.done
        legal = self.legal().gather(1, action.clamp(0, 2).unsqueeze(1)).squeeze(1)
        if bool((live & ~legal).any()):
            bad = int(torch.nonzero(live & ~legal)[0])
            raise ValueError(f"illegal action {int(action[bad])} in hand {bad}; legal: {self.legal()[bad].tolist()}")

        seat = self.to_act
        is_fold = live & (action == FOLD)
        puts_in = live & (action != FOLD)
        is_raise = live & (action == RAISE)

        self.folded[self.ar, seat] |= is_fold
        call = torch.minimum(self.owed(), self.stack[self.ar, seat])
        self._put_in(seat, call, puts_in)
        extra = torch.minimum(amount.clamp(min=0), self.stack[self.ar, seat])
        self._put_in(seat, extra, is_raise)
        self.raises += is_raise.long()
        self.acted[self.ar, seat] |= live

        self._progress(live, seat)

    def _progress(self, live, seat):
        other = 1 - seat
        any_fold = self.folded.any(1)
        matched = self.allin | (self.acted & (self.bet == self.current_bet.unsqueeze(1)))
        complete = (matched | self.folded).all(1)
        can_act = (~self.folded & ~self.allin).sum(1)

        ends_by_fold = live & any_fold
        next_player = live & ~any_fold & ~complete
        runout = live & ~any_fold & complete & (can_act <= 1)
        advance = live & ~any_fold & complete & (can_act > 1)

        self.to_act = torch.where(next_player, other, self.to_act)
        self.street = torch.where(ends_by_fold | runout, SHOWDOWN, self.street)

        # A new street: betting resets; after the river the hand is over. The big blind acts first.
        self.bet[advance] = 0
        self.acted[advance] = False
        self.raises = torch.where(advance, 0, self.raises)
        self.street = torch.where(advance, torch.where(self.street >= 3, SHOWDOWN, self.street + 1), self.street)
        bb_can_act = ~self.folded[self.ar, 1 - self.dealer] & ~self.allin[self.ar, 1 - self.dealer]
        self.to_act = torch.where(advance, torch.where(bb_can_act, 1 - self.dealer, self.dealer), self.to_act)

    # ------------------------------------------------------------------ results

    def scores(self) -> torch.Tensor:
        """``[N, 2]`` eval7 scores of each seat's best hand on the full board."""
        cards = torch.cat([self.hole.reshape(self.n * 2, 2), self.board.repeat_interleave(2, dim=0)], dim=1)
        return self.evaluate(cards).reshape(self.n, 2).long()

    def payouts(self) -> torch.Tensor:
        """``[N, 2]`` chips each seat receives from the pot. Every hand must be finished."""
        if not bool(self.done.all()):
            raise RuntimeError("payouts() before every hand finished")
        c0, c1 = self.contrib[:, 0], self.contrib[:, 1]
        pot = c0 + c1
        out = torch.zeros(self.n, 2, dtype=torch.float64, device=self.device)

        folded = self.folded.any(1)
        winner = torch.where(self.folded[:, 0], 1, 0)
        out[self.ar[folded], winner[folded]] = pot[folded].double()

        sd = ~folded
        s = self.scores()
        matched = torch.minimum(c0, c1).double()
        share0 = torch.where(s[:, 0] > s[:, 1], 1.0, torch.where(s[:, 0] < s[:, 1], 0.0, 0.5)).double()
        excess = (c0 - c1).double()
        out[:, 0] = torch.where(sd, 2 * matched * share0 + excess.clamp(min=0), out[:, 0])
        out[:, 1] = torch.where(sd, 2 * matched * (1 - share0) + (-excess).clamp(min=0), out[:, 1])
        return out

    def profits(self) -> torch.Tensor:
        """``[N, 2]`` net chips won by each seat."""
        return self.payouts() - self.contrib.double()
