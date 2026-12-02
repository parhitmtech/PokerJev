"""The opponent model's encodings, its query independence, the evaluation math, and that it can learn."""

import torch

from pokerjev.opponents import population as pop
from pokerjev.opponents.model import OpponentModel, hand_tokens, query_tokens
from pokerjev.opponents.simulate import pack, play
from pokerjev.opponents.train import (
    best_responses,
    by_code,
    equilibrium_tables,
    evaluate,
    from_code,
    loss_fn,
    make_batch,
    seat_averaged_value,
)
from pokerjev.solvers.cfr import best_response_value


def test_query_encodes_what_the_history_token_shows_up_to_that_decision():
    game = pop.game()
    opp = pop.profiles(pop.sample_styles(4, torch.Generator().manual_seed(0)))
    hands = play(game, pack(opp), pack(opp), torch.randint(0, 2, (400,)), torch.arange(4).repeat_interleave(100),
                 torch.Generator().manual_seed(1))
    full = hand_tokens(hands, game)
    for g in range(400):
        seat = int(hands.learner_seat[g])
        for j in range(8):
            if int(hands.actors[g, j]) != seat:
                continue
            card = hands.cards[g, seat]
            q, legal = query_tokens(game, hands.decisions[g, j].view(1), card.view(1))
            expected = full[g].clone()
            expected[12 + 4 * j: 44] = 0  # actions from this decision on are not known yet
            expected[4:8] = 0  # the opponent's card is never known at a decision
            expected[44:] = 0  # nor the result; and it is a query, not a past hand
            if game.decision_nodes[int(hands.decisions[g, j])].board is None:
                expected[8:12] = 0  # the board is not dealt yet
            assert torch.equal(q[0], expected), (g, j)
            assert bool(legal[0, hands.actions[g, j]])  # the action actually taken is legal there


def test_code_layout_round_trip():
    game = pop.game()
    tables = pop.profiles(pop.sample_styles(3, torch.Generator().manual_seed(2)))
    back = from_code(game, by_code(game, tables))
    assert all(torch.equal(a, b) for a, b in zip(tables, back))


def test_queries_are_answered_independently_and_illegal_actions_get_nothing():
    torch.manual_seed(0)
    model = OpponentModel(d=32, encoder_layers=1, decoder_layers=1, max_hands=10).eval()
    b = make_batch(2, 10, 6, "cpu", torch.Generator().manual_seed(3))
    with torch.no_grad():
        all_q = model(b.context, b.length, b.queries, b.legal)
        one_q = model(b.context, b.length, b.queries[:, :1], b.legal[:, :1])
    assert torch.allclose(all_q[:, :1], one_q, atol=1e-6)
    assert torch.all(all_q.exp()[~b.legal] == 0)


def test_value_of_the_best_response_and_the_equilibrium():
    game = pop.game()
    styles = pop.archetype_styles(["maniac", "nit"])
    opp = pop.profiles(styles)
    br = seat_averaged_value(game, best_responses(game, opp, "cpu"), opp, "cpu")
    bg = game.batched(2)
    expected = (best_response_value(bg, opp, 0) + best_response_value(bg, opp, 1)) / 2
    assert torch.allclose(br, expected)
    eq = seat_averaged_value(game, equilibrium_tables("cpu"), opp, "cpu")
    assert torch.all(eq < br)


def test_a_short_training_run_learns_to_exploit_a_fixed_opponent():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = OpponentModel(d=32, encoder_layers=1, decoder_layers=1, max_hands=8)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    maniac = pop.archetype_styles(["maniac"]).repeat(16, 1)
    for _ in range(150):
        loss = loss_fn(model, make_batch(16, 8, 16, "cpu", gen, styles=maniac))
        opt.zero_grad()
        loss.backward()
        opt.step()
    r = evaluate(model, pop.archetype_styles(["maniac"]), [0, 8], "cpu", repeats=2)
    assert r["captured"][0][0] > 0.5  # most of the gap between the equilibrium and the best response


def test_value_batches_are_consistent_with_the_best_response():
    b = make_batch(8, 10, 32, "cpu", torch.Generator().manual_seed(5), objective="value")
    legal = b.legal
    vals = b.values.masked_fill(~legal, float("-inf"))
    spread = vals.amax(-1) - b.values.masked_fill(~legal, float("inf")).amin(-1)
    assert torch.all(spread > 0)  # every query is informative
    unique = (vals >= vals.amax(-1, keepdim=True) - 1e-9).sum(-1) == 1
    best_by_value = vals.argmax(-1)
    best_by_target = b.target.argmax(-1)
    assert torch.equal(best_by_value[unique], best_by_target[unique])  # the values point at the best response


def test_a_short_value_objective_run_learns_to_exploit_a_fixed_opponent():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = OpponentModel(d=32, encoder_layers=1, decoder_layers=1, max_hands=8)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    maniac = pop.archetype_styles(["maniac"]).repeat(16, 1)
    for _ in range(150):
        loss = loss_fn(model, make_batch(16, 8, 32, "cpu", gen, styles=maniac, objective="value"), "value")
        opt.zero_grad()
        loss.backward()
        opt.step()
    r = evaluate(model, pop.archetype_styles(["maniac"]), [0, 8], "cpu", repeats=2)
    assert r["captured"][0][0] > 0.5


def test_kl_batches_carry_the_smoothed_equilibrium_and_cover_every_decision():
    b = make_batch(8, 10, 64, "cpu", torch.Generator().manual_seed(6), objective="value", kl=0.1)
    assert b.reference is not None
    assert torch.all(b.reference[b.legal] > 0) and torch.all(b.reference[~b.legal] == 0)
    assert torch.allclose(b.reference.sum(-1), torch.ones(8, 64))


def test_kl_penalty_is_the_value_loss_plus_the_divergence_from_the_reference():
    torch.manual_seed(0)
    model = OpponentModel(d=32, encoder_layers=1, decoder_layers=1, max_hands=10)
    b = make_batch(4, 10, 16, "cpu", torch.Generator().manual_seed(7), objective="value", kl=0.3)
    with torch.no_grad():
        p = model(b.context, b.length, b.queries, b.legal).exp()
        kl = torch.where(b.legal, p * (p.clamp_min(1e-30).log() - b.reference.clamp_min(1e-30).log()), 0.0).sum(-1)
        expected = loss_fn(model, b, "value") + 0.3 * kl.mean()
        assert torch.allclose(loss_fn(model, b, "value", kl=0.3), expected, atol=1e-6)
        assert torch.all(kl >= -1e-6)


def test_a_large_kl_weight_keeps_the_model_near_the_equilibrium():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    maniac = pop.archetype_styles(["maniac"])
    scores = {}
    for kl in (0.0, 10.0):
        model = OpponentModel(d=32, encoder_layers=1, decoder_layers=1, max_hands=8)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        for _ in range(150):
            loss = loss_fn(model, make_batch(16, 8, 32, "cpu", gen, styles=maniac.repeat(16, 1), objective="value",
                                             kl=kl), "value", kl=kl)
            opt.zero_grad()
            loss.backward()
            opt.step()
        r = evaluate(model, maniac, [0, 8], "cpu", repeats=2)
        scores[kl] = (r["captured"][0][0], r["exploitability"][0][0])
    assert scores[10.0][0] < scores[0.0][0]  # it exploits less
    assert scores[10.0][1] < scores[0.0][1]  # and is less exploitable
