"""Phase 4b groundwork: river prompts, solver-graded spots, and the language-model readout on them."""

import json
import random
from dataclasses import asdict

import pytest
import torch

from pokerjev.llm.river_spots import action_values, random_boards, solve_and_sample
from pokerjev.llm.river_text import options, query_text, tree
from pokerjev.solvers.cfr import CFRPlus, expected_value
from pokerjev.solvers.limit_games import FOLD
from pokerjev.solvers.river import card_id
from pokerjev.solvers.river_batch import RiverBatch

BOARDS = [["Ks", "9d", "5h", "2c", "2s"]]


@pytest.fixture(scope="module")
def solved():
    game = RiverBatch(BOARDS, 100, 400, dtype=torch.float64)
    solver = CFRPlus(game)
    solver.iterate(20)
    return game, solver.average()


@pytest.mark.parametrize("pot,stack", [(100, 400), (200, 300), (60, 470)])
def test_options_match_the_tree(pot, stack):
    t = tree(pot, stack)
    half = pot // 2
    for i, node in enumerate(t.decision_nodes):
        opts = options(pot, stack, i)
        assert len(opts) == len(node.actions) <= 6
        owed = max(node.contrib) - node.contrib[node.player]
        assert (opts[0][1] == "fold") == (FOLD in node.actions) == bool(owed)
        for (_, text), a in zip(opts, node.actions):
            if a.startswith("b"):
                total = max(node.contrib) + int(a[1:]) - half
                assert text.split(" (")[0].endswith(f" {total}")
                assert text.endswith("(all-in)") == (total == stack)
        q = query_text(pot, stack, i, (12, 25))
        assert q.count(") ") == len(opts) and "Your hand: Ad Ac." in q


def test_action_values_reproduce_the_game_value(solved):
    game, avg = solved
    table = action_values(game, avg)
    r0, _ = game.initial_reach()
    root = table[game.root.index]
    ev = (r0 * (avg[0] * root["q"]).sum(-1)).sum(-1)
    assert torch.allclose(ev, torch.as_tensor(expected_value(game, avg)), atol=1e-9)
    assert all(bool((t["mass"] >= -1e-12).all()) for t in table.values())


def test_spots_are_graded_and_drawn_as_asked():
    spots, expl = solve_and_sample(BOARDS, 100, 400, 20, 40, random.Random(0), dtype=torch.float64, off_path=0.25)
    assert len(spots) == 40 and sum(s.on_path for s in spots) == 30
    assert expl.shape == (1,) and float(expl[0]) >= 0
    t = tree(100, 400)
    for s in spots:
        n = len(t.decision_nodes[s.node].actions)
        assert len(s.values) == len(s.equilibrium) == n
        assert abs(sum(s.equilibrium) - 1) < 1e-6
        assert max(s.values) - min(s.values) > 1e-4  # informative
        assert not set(s.hand) & {card_id(c) for c in BOARDS[0]}  # never uses a board card
    json.dumps([asdict(s) for s in spots])  # serializable


def test_river_readout_matches_a_full_forward_pass(tmp_path):
    pytest.importorskip("transformers")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from pokerjev.llm.policy import RiverLLM
    from pokerjev.llm.river_data import load
    from pokerjev.llm.river_text import LETTERS

    class Codec:
        def token_id(self, text):
            return 1 + LETTERS.index(text)

        def prefix_ids(self, text):
            return [10 + ord(c) % 50 for c in text[-200:]]

        def query_ids(self, text):
            return [10 + ord(c) % 50 for c in text]

    spots, _ = solve_and_sample(BOARDS, 100, 400, 5, 12, random.Random(1), dtype=torch.float64)
    path = tmp_path / "spots.jsonl"
    path.write_text("".join(json.dumps(asdict(s)) + "\n" for s in spots))
    (ex,) = load(path)
    assert len(ex.queries) == 12

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
    model = Qwen3ForCausalLM(cfg).eval()
    llm = RiverLLM(model, Codec(), chunk=5)
    prefix = llm.prefix_for(ex)
    with torch.no_grad():
        got = llm.log_policy(prefix, ex.queries)
        for q, row, legal in zip(ex.queries, got, ex.legal):
            logits = model(torch.tensor([prefix + llm.encode_query(q)])).logits[0, -1].float()
            expected = torch.full((6,), float("-inf"))
            expected[legal] = torch.log_softmax(logits[llm.letters[legal]], -1)
            assert torch.allclose(row, expected, atol=1e-4)
    assert torch.equal(torch.isfinite(got), ex.legal)


def test_random_boards_have_five_distinct_cards():
    for board in random_boards(50, random.Random(3)):
        assert len(set(board)) == 5
