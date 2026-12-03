"""The Leduc text, the language-model strategy readout (with a tiny random model, no download), and the losses."""

import pytest
import torch

from pokerjev.llm.leduc_data import sample_examples
from pokerjev.llm.leduc_text import WORDS, hand_text, legal_words, prefix_text, query_text
from pokerjev.llm.losses import exact_loss, grpo_loss, regret
from pokerjev.opponents import population as pop
from pokerjev.opponents.simulate import ACTION_CODE, pack, play
from pokerjev.opponents.train import equilibrium_tables, evaluate_policies

transformers = pytest.importorskip("transformers")


def _hands(n=40, seed=1):
    game = pop.game()
    opp = pop.profiles(pop.sample_styles(1, torch.Generator().manual_seed(seed)))
    return game, play(game, pack(equilibrium_tables("cpu")), pack(opp), torch.arange(n) % 2,
                      torch.zeros(n, dtype=torch.long), torch.Generator().manual_seed(seed))


def test_query_lists_exactly_the_legal_actions():
    game = pop.game()
    for i, node in enumerate(game.decision_nodes):
        text = query_text(game, i, 0)
        listed = text.split("Legal actions: ")[1].split(".")[0].split(", ")
        assert listed == [w for _, w in legal_words(node)]
        assert [c for c, _ in legal_words(node)] == [ACTION_CODE[a] for a in node.actions]


def test_past_hands_show_the_result_and_hide_the_unrevealed_card():
    game, hands = _hands()
    for g in range(hands.cards.shape[0]):
        text = hand_text(game, hands, g, 1)
        assert ("Showdown: opponent had" in text) == bool(hands.showdown[g])
        learner = int(hands.learner_seat[g])
        won = float(hands.payoff0[g]) * (1 if learner == 0 else -1)
        amount = int(text.split("You won " if won >= 0 else "You lost ")[-1].split(" chip")[0]) if won else 0
        assert amount == abs(round(won))
        assert ("Board:" in text) == bool(hands.board_dealt[g])


class FakeCodec:
    """Character-level ids, for a tiny random model."""

    word_ids = {w: i + 1 for i, w in enumerate(WORDS)}

    def prefix_ids(self, text):
        return [10 + ord(c) % 50 for c in text[-300:]]

    def query_ids(self, text):
        return [10 + ord(c) % 50 for c in text]


def _tiny_llm(chunk=7):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from pokerjev.llm.policy import LeducLLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
    model = Qwen3ForCausalLM(cfg).eval()
    return model, LeducLLM(model, FakeCodec(), pop.game(), chunk=chunk)


def test_cached_prefix_readout_matches_a_full_forward_pass():
    model, llm = _tiny_llm()
    game, hands = _hands()
    prefix = llm.prefix_ids(hands, range(5))
    queries = [(0, 0), (3, 2), (40, 5), (185, 4), (100, 1), (7, 3), (9, 0), (11, 1), (12, 2)]
    with torch.no_grad():
        got = llm.log_policy(prefix, queries)
        for (node, card), row in zip(queries, got):
            ids = torch.tensor([prefix + llm.query_ids(node, card)])
            logits = model(ids).logits[0, -1].float()
            legal = llm.legal[node]
            expected = torch.full((3,), float("-inf"))
            expected[legal] = torch.log_softmax(logits[llm.word_ids[node][legal]], -1)
            assert torch.allclose(row, expected, atol=1e-4)


def test_strategy_is_a_distribution_and_suits_agree():
    _, llm = _tiny_llm(chunk=128)
    game = pop.game()
    tables = llm.strategy(llm.codec.prefix_ids(prefix_text(game, None, [])))
    assert len(tables) == len(game.decision_nodes)
    for node, t in zip(game.decision_nodes, tables):
        assert t.shape == (game.n_cards, len(node.actions))
        assert torch.allclose(t.sum(-1), torch.ones(game.n_cards, dtype=t.dtype))
        assert torch.equal(t[0::2], t[1::2])


def test_the_language_model_is_scored_like_any_other_method():
    _, llm = _tiny_llm(chunk=256)
    styles = pop.archetype_styles(["maniac", "nit"])
    r = evaluate_policies(llm.policy_at("cpu"), styles, [0, 2], "cpu", repeats=1)
    assert all(torch.isfinite(torch.tensor(row)).all() for row in r["exploitability"])
    assert all(x > 0 for x in r["exploitability"][0])  # a random model is exploitable


def test_examples_and_losses():
    ex = sample_examples(3, 6, 5, torch.Generator().manual_seed(0))
    assert len(ex) == 3 and all(len(e.queries) == 5 and len(e.indices) <= 6 for e in ex)
    values, legal = ex[0].values, ex[0].legal
    best = values.masked_fill(~legal, float("-inf")).argmax(-1)
    greedy = torch.full((5, 3), -30.0).scatter(1, best[:, None], 0.0).masked_fill(~legal, float("-inf"))
    greedy = torch.log_softmax(greedy, -1)
    assert torch.all(regret(greedy, values, legal) < 1e-6)

    logits = torch.zeros(5, 3, requires_grad=True)
    logp = torch.log_softmax(logits.masked_fill(~legal, float("-inf")), -1)
    exact_loss(logp, values, legal).backward()
    assert torch.all(logits.grad.gather(1, best[:, None]) <= 0)  # descending raises the best action's logit

    same = torch.ones(5, 3)
    zero = torch.log_softmax(torch.zeros(5, 3), -1).requires_grad_()
    grpo_loss(zero, same, 8, torch.Generator().manual_seed(0)).backward()
    assert torch.all(zero.grad == 0)  # equal rewards: no advantage, no update


def test_kl_gradient_is_finite_with_illegal_actions_regression():
    from pokerjev.llm.losses import kl_to_reference

    legal = torch.tensor([[False, True, True], [True, True, True]])
    logits = torch.randn(2, 3, requires_grad=True)
    logp = torch.log_softmax(logits.masked_fill(~legal, float("-inf")), -1)
    ref = torch.log_softmax(torch.randn(2, 3).masked_fill(~legal, float("-inf")), -1)
    kl = kl_to_reference(logp, ref, legal)
    kl.backward()
    assert torch.isfinite(kl) and kl >= 0
    assert torch.isfinite(logits.grad).all()


def test_grpo_without_std_weights_decisions_by_their_stakes():
    logp = torch.log_softmax(torch.zeros(2, 3), -1).requires_grad_()
    values = torch.tensor([[0.0, 0.001, 0.0], [0.0, 5.0, 0.0]])
    grads = {}
    for norm in (True, False):
        logp.grad = None
        grpo_loss(logp, values, 64, torch.Generator().manual_seed(0), normalize_std=norm).backward()
        grads[norm] = logp.grad[:, 1].abs()
    assert grads[True][1] / grads[True][0] < 2  # normalized: both decisions pushed about equally
    assert grads[False][1] / grads[False][0] > 1000  # unnormalized: in proportion to the stakes
    from pokerjev.llm.losses import entropy

    legal = torch.tensor([[True, True, False]])
    h = entropy(torch.log_softmax(torch.zeros(1, 3).masked_fill(~legal, float("-inf")), -1), legal)
    assert torch.allclose(h, torch.log(torch.tensor([2.0])))


def test_temperature_calibration_hits_the_target_entropy():
    from pokerjev.llm.losses import entropy

    _, llm = _tiny_llm(chunk=64)
    head = llm.model.lm_head
    with torch.no_grad():
        head.weight.mul_(3000)  # a very confident model, like an instruction-tuned one
    examples = sample_examples(3, 4, 8, torch.Generator().manual_seed(1))

    def mean_ratio():
        hs, mx = [], []
        with torch.no_grad():
            for ex in examples:
                lp = llm.log_policy(llm.prefix_ids(ex.hands, ex.indices), ex.queries)
                hs.append(entropy(lp, ex.legal))
                mx.append(ex.legal.float().sum(-1).log())
        return float((torch.cat(hs) / torch.cat(mx)).mean())

    assert mean_ratio() < 0.2
    t = llm.calibrate_temperature(examples, 0.5)
    assert t > 1 and abs(mean_ratio() - 0.5) < 0.01


def test_entropy_bonus_pushes_toward_uniform():
    from pokerjev.llm.losses import entropy

    legal = torch.tensor([[True, True, True]])
    logits = torch.tensor([[2.0, 0.0, -1.0]], requires_grad=True)
    (-entropy(torch.log_softmax(logits, -1), legal, differentiable=True).sum()).backward()
    assert logits.grad[0, 0] > 0 and logits.grad[0, 2] < 0  # descending lowers the favourite, raises the least


def test_normalized_exact_loss_is_scale_free():
    legal = torch.tensor([[True, True, True], [True, True, False]])
    values = torch.tensor([[0.0, 0.01, -0.02], [1.0, -1.0, 0.0]])
    grads = []
    for scale in (1.0, 100.0):
        logits = torch.zeros(2, 3, requires_grad=True)
        logp = torch.log_softmax(logits.masked_fill(~legal, float("-inf")), -1)
        exact_loss(logp, values * scale, legal, normalize=True).backward()
        grads.append(logits.grad.clone())
    assert torch.allclose(grads[0], grads[1], rtol=1e-3, atol=1e-6)  # the same push whatever the stakes


def test_reusing_a_shared_prefix_gives_the_same_policy():
    _, fresh = _tiny_llm(chunk=64)
    _, reused = _tiny_llm(chunk=64)
    reused.reuse_prefix = True
    a = [10 + (7 * i) % 50 for i in range(120)]
    b = a[:80] + [10 + (3 * i) % 50 for i in range(30)]  # shares 80 tokens with a
    queries = [(0, 0), (40, 5), (185, 4)]
    with torch.no_grad():
        for prefix in (a, b, b, a[:60], a):  # a new prefix, a shared head, the same one again, a shorter one
            assert torch.allclose(reused.log_policy(prefix, queries), fresh.log_policy(prefix, queries), atol=1e-5)
