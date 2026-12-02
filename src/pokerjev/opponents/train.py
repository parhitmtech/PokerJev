"""Train the in-context opponent model on Leduc, and evaluate it exactly.

**One training batch** (all on one device):

1. Sample ``E`` opponent styles (``population.sample_styles``) and build their strategy profiles.
2. Compute each opponent's exact best response, for the learner in either seat. That is the training target.
3. Play ``K`` hands per opponent with the learner using the equilibrium and the seats alternating. These are the
   *history*; each opponent gets a random number of them, 0 to ``K``.
4. Play a few more hands per opponent and take the learner's decision points in them as *queries*. Half of those
   hands use the equilibrium for the learner and half the best response, so the model also learns at decision
   points that only best-response play reaches.
5. Loss: cross-entropy between the model's strategy and the best response at each query.

**Evaluation is exact.** For an opponent and a history of ``n`` hands, the model's whole strategy (every decision
node, every card, both seats) is read out and scored with the solver:

* *value*: what it wins per hand against that opponent, averaged over the two seats;
* *captured*: its value as a fraction of the gap between the equilibrium (0) and the best response (1);
* *exploitability*: what a perfect adversary would win against it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch

from pokerjev.opponents import population as pop
from pokerjev.opponents.model import OpponentModel, hand_tokens, query_tokens
from pokerjev.opponents.simulate import ACTION_CODE, MAX_ACTIONS, pack, play
from pokerjev.solvers.cfr import best_response_policy, expected_value, exploitability


def by_code(game, tables: List[torch.Tensor]) -> torch.Tensor:
    """Per-node ``[E, cards, actions]`` tables (in each node's action order) -> ``[nodes, E, cards, 3]`` indexed by
    action code (fold, call, raise)."""
    e, n = tables[0].shape[0], tables[0].shape[1]
    out = torch.zeros(len(tables), e, n, 3, dtype=tables[0].dtype, device=tables[0].device)
    for i, (node, t) in enumerate(zip(game.decision_nodes, tables)):
        for k, a in enumerate(node.actions):
            out[i, :, :, ACTION_CODE[a]] = t[..., k]
    return out


def from_code(game, coded: torch.Tensor) -> List[torch.Tensor]:
    """Inverse of ``by_code``: ``[nodes, E, cards, 3]`` -> per-node tables in each node's action order."""
    return [coded[i][..., [ACTION_CODE[a] for a in node.actions]] for i, node in enumerate(game.decision_nodes)]


def best_responses(game, profiles: List[torch.Tensor], device) -> List[torch.Tensor]:
    """Per node, the best response of whichever player acts there, against ``profiles``."""
    bg = game.batched(profiles[0].shape[0], device=device)
    br = {s: best_response_policy(bg, profiles, s)[0] for s in (0, 1)}
    return [br[node.player][i] for i, node in enumerate(game.decision_nodes)]


def equilibrium_tables(device, dtype=torch.float64) -> List[torch.Tensor]:
    return [torch.as_tensor(t, dtype=dtype, device=device).unsqueeze(0) for t in pop.equilibrium()]


@dataclass
class Batch:
    context: torch.Tensor  # [E, K, 46]
    length: torch.Tensor  # [E]
    queries: torch.Tensor  # [E, Q, 46]
    legal: torch.Tensor  # [E, Q, 3]
    target: torch.Tensor  # [E, Q, 3]


def make_batch(episodes: int, hands: int, queries: int, device, generator: torch.Generator,
               styles: torch.Tensor | None = None, query_hands: int = 4, safety: float = 0.0) -> Batch:
    """``safety`` mixes the equilibrium into the target, ``(1 - safety) * best response + safety * equilibrium``,
    trading exploitation of the opponent for robustness against being exploited."""
    game = pop.game()
    styles = pop.sample_styles(episodes, generator) if styles is None else styles
    e = styles.shape[0]
    profiles = pop.profiles(styles.to(device))
    br = best_responses(game, profiles, device)
    opp, eq, br_packed = pack(profiles), pack(equilibrium_tables(device)), pack(br)
    target = by_code(game, br)  # [D, E, cards, 3]
    if safety:
        target = (1 - safety) * target + safety * by_code(game, equilibrium_tables(device))

    sim_gen = torch.Generator(device=device).manual_seed(int(torch.randint(1 << 62, (1,), generator=generator)))
    episode = torch.arange(e, device=device).repeat_interleave(hands)
    seat = (torch.arange(hands, device=device) % 2).repeat(e)
    history = play(game, eq, opp, seat, episode, sim_gen)
    context = hand_tokens(history, game).view(e, hands, -1)
    length = torch.randint(0, hands + 1, (e,), generator=generator).to(device)

    # Query hands: the learner plays the equilibrium in half of them and the best response in the other half.
    seat2 = torch.randint(0, 2, (e * query_hands,), generator=generator).to(device)
    half = query_hands // 2
    q_eq = play(game, eq, opp, seat2.view(e, query_hands)[:, :half].reshape(-1),
                torch.arange(e, device=device).repeat_interleave(half), sim_gen)
    q_br = play(game, br_packed, opp, seat2.view(e, query_hands)[:, half:].reshape(-1),
                torch.arange(e, device=device).repeat_interleave(query_hands - half), sim_gen)
    nodes = torch.cat([q_eq.decisions.view(e, -1), q_br.decisions.view(e, -1)], dim=1)  # [E, J*8]
    actors = torch.cat([q_eq.actors.view(e, -1), q_br.actors.view(e, -1)], dim=1)
    learner = torch.cat([q.learner_seat.view(e, -1).repeat_interleave(MAX_ACTIONS, dim=1) for q in (q_eq, q_br)], 1)
    cards_mine = torch.cat([
        q.cards[torch.arange(q.cards.shape[0], device=device), q.learner_seat].view(e, -1).repeat_interleave(MAX_ACTIONS, 1)
        for q in (q_eq, q_br)], 1)
    candidate = (nodes >= 0) & (actors == learner)
    pick = torch.multinomial(candidate.double(), queries, replacement=True, generator=sim_gen)  # [E, Q]
    q_node = nodes.gather(1, pick)
    q_card = cards_mine.gather(1, pick)
    tokens, legal = query_tokens(game, q_node, q_card)
    ep_index = torch.arange(e, device=device).unsqueeze(1).expand_as(q_node)
    return Batch(context, length, tokens, legal, target[q_node, ep_index, q_card].float())


def loss_fn(model: OpponentModel, batch: Batch) -> torch.Tensor:
    logp = model(batch.context, batch.length, batch.queries, batch.legal)
    return -(batch.target * torch.where(batch.legal, logp, 0.0)).sum(-1).mean()


# ---------------------------------------------------------------------------------------------- evaluation


@torch.no_grad()
def model_profile(model: OpponentModel, context: torch.Tensor, length: torch.Tensor) -> List[torch.Tensor]:
    """The model's full strategy for each history: per node ``[E, cards, actions]``."""
    game = pop.game()
    device = context.device
    d, n = len(game.decision_nodes), game.n_cards
    node = torch.arange(d, device=device).repeat_interleave(n)
    card = torch.arange(n, device=device).repeat(d)
    tokens, legal = query_tokens(game, node, card)
    e = context.shape[0]
    memory, pad = model.encode(context, length)
    logp = model.decide(memory, pad, tokens.unsqueeze(0).expand(e, -1, -1), legal.unsqueeze(0).expand(e, -1, -1))
    coded = logp.exp().double().view(e, d, n, 3).permute(1, 0, 2, 3)  # [D, E, cards, 3]
    return from_code(game, coded)


def seat_averaged_value(game, learner: List[torch.Tensor], opponent: List[torch.Tensor], device) -> torch.Tensor:
    """What the learner wins per hand, averaged over the two seats, with its tables at its own nodes."""
    bg = game.batched(opponent[0].shape[0], device=device)
    values = []
    for seat in (0, 1):
        mixed = [torch.where(torch.tensor(nd.player == seat, device=device), lt.expand_as(ot), ot)
                 for nd, lt, ot in zip(game.decision_nodes, learner, opponent)]
        v = expected_value(bg, mixed)
        values.append(v if seat == 0 else -v)
    return (values[0] + values[1]) / 2


def evaluation_histories(styles: torch.Tensor, k: int, device, repeats: int = 4, seed: int = 0):
    """The histories every method is scored on: ``repeats`` independent ``k``-hand histories per style, played with
    the learner on the equilibrium and the seats alternating. Same styles, ``k``, device and seed: same histories."""
    game = pop.game()
    gen = torch.Generator(device=device).manual_seed(seed)
    styles = styles.to(device).repeat_interleave(repeats, 0)
    e = styles.shape[0]
    profiles = pop.profiles(styles)
    episode = torch.arange(e, device=device).repeat_interleave(k)
    seat = (torch.arange(k, device=device) % 2).repeat(e)
    history = play(game, pack(equilibrium_tables(device)), pack(profiles), seat, episode, gen)
    return profiles, history


@torch.no_grad()
def evaluate(model: OpponentModel, styles: torch.Tensor, lengths: Sequence[int], device, repeats: int = 4,
             seed: int = 0) -> Dict:
    """Exact value, captured fraction and exploitability of the model against each style, per history length."""
    model.eval()
    out = evaluate_policies(
        lambda history, context, n: model_profile(model, context, torch.full((context.shape[0],), n, device=device)),
        styles, lengths, device, repeats, seed)
    model.train()
    return out


@torch.no_grad()
def evaluate_policies(policy_at, styles: torch.Tensor, lengths: Sequence[int], device, repeats: int = 4,
                      seed: int = 0) -> Dict:
    """Score any in-context method exactly. ``policy_at(history, context, n)`` returns the method's per-node tables
    ``[E, cards, actions]`` after the first ``n`` hands of each history (``context`` is the history as tokens)."""
    game = pop.game()
    k = max(lengths)
    profiles, history = evaluation_histories(styles, k, device, repeats, seed)
    e = profiles[0].shape[0]
    context = hand_tokens(history, game).view(e, k, -1)

    eq_value = seat_averaged_value(game, equilibrium_tables(device), profiles, device)
    br_value = seat_averaged_value(game, best_responses(game, profiles, device), profiles, device)
    out = {"lengths": list(lengths), "equilibrium_value": [], "best_response_value": [], "value": [],
           "captured": [], "exploitability": []}
    per_opponent = lambda x: x.view(-1, repeats).mean(1).tolist()  # noqa: E731
    out["equilibrium_value"] = per_opponent(eq_value)
    out["best_response_value"] = per_opponent(br_value)
    for n in lengths:
        prof = policy_at(history, context, n)
        v = seat_averaged_value(game, prof, profiles, device)
        captured = (v - eq_value) / (br_value - eq_value).clamp(min=1e-9)
        out["value"].append(per_opponent(v))
        out["captured"].append(per_opponent(captured))
        out["exploitability"].append(per_opponent(exploitability(game.batched(e, device=device), prof)))
    return out
