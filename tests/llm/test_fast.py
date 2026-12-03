"""``FastDecisions``: one forward pass per decision after a cached fixed start must give the same policy as the plain
readout (here without compiling, on the CPU; the GPU benchmark checks the compiled path against it too)."""

import pytest
import torch

from pokerjev.llm.river_text import RULES, prefix_text

transformers = pytest.importorskip("transformers")


def test_fast_path_matches_the_plain_readout():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from pokerjev.llm.fast import FastDecisions
    from pokerjev.llm.policy import RiverLLM
    from tests.llm.test_player import FakeCodec

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
    llm = RiverLLM(Qwen3ForCausalLM(cfg).eval(), FakeCodec(), temperature=0.7)
    codec = llm.codec
    codec.prefix_ids = lambda text: [10 + ord(c) % 50 for c in text]  # the whole text, so prompts share the rules
    fixed = codec.prefix_ids(RULES + "\n\n")
    fast = FastDecisions(llm, fixed, lengths=(384, 512), compile=False)  # characters are tokens here
    board = ["Ks", "9d", "5h", "2c", "2s"]
    queries = [(100, 400, 0, (12, 25)), (100, 400, 3, (0, 1)), (60, 470, 5, (30, 44)), (100, 400, 0, (12, 25))]
    with torch.no_grad():
        for q in queries:
            prefix = codec.prefix_ids(prefix_text(board, q[0], q[1]))
            got, want = fast.log_policy(prefix, q), llm.log_policy(prefix, [q])[0]
            legal = torch.isfinite(want)
            assert torch.equal(torch.isfinite(got), legal)
            assert torch.allclose(got[legal], want[legal], atol=1e-5)
        long = codec.prefix_ids(prefix_text(board, 100, 400) + "x" * 600)  # longer than every length: the plain path
        assert torch.allclose(fast.log_policy(long, queries[0]), llm.log_policy(long, [queries[0]])[0], equal_nan=True)
    assert fast.stats == {"fast": 4, "fallback": 1}
