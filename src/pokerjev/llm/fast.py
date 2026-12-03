"""One decision at a time, fast: a fixed prompt start computed once, and one forward pass per decision replayed as a
CUDA graph.

The Phase 4c benchmark found ``decide()`` at 79 ms per decision on an A100 with the adapter merged, and found that
the prompt's length was not the cost: keeping the rules' keys and values between calls saved 4 ms. At batch 1 each of
a call's two forward passes spends about 35-40 ms launching an 8B model's kernels one by one. So:

- **One pass per decision.** The rules, the same in every prompt, are run once into a ``StaticCache``. A decision runs
  only what follows them (the board, the pot, the hand, the options), padded at the end to a fixed length (64, 128 or
  256 tokens). Attention is causal, so no real token sees the padding: the last real token's output is unchanged.
- **Replayed, not launched.** Fixed shapes and fixed tensor addresses let ``torch.compile(mode="reduce-overhead")``
  capture each length's pass as a CUDA graph and replay it with one launch.

Before a pass the cache's fill count is set back to the end of the rules, so each decision writes over the last one's
positions; positions past the current one are masked. A prompt whose tokens do not start with the rules' tokens (a
tokenizer merging across the boundary), or that does not fit the longest length, takes ``PromptPolicy.log_policy``
instead; ``stats`` counts both kinds.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from pokerjev.llm.policy import PromptPolicy, _backbone


class FastDecisions:
    """``log_policy(prefix, query)`` for one query at a time, for a ``PromptPolicy`` whose prefixes all start with
    ``fixed`` (token ids). Inference only: the weights must not change after construction."""

    def __init__(self, llm: PromptPolicy, fixed: List[int], lengths: Sequence[int] = (64, 128, 256),
                 compile: bool = True):
        from transformers import StaticCache

        self.llm, self.fixed, self.lengths = llm, list(fixed), sorted(lengths)
        self.body, self.head = _backbone(llm.model)
        dev = llm.device
        config = llm.model.config
        self.cache = StaticCache(config=config, max_cache_len=len(fixed) + self.lengths[-1])
        with torch.no_grad():
            self.body(input_ids=torch.tensor([self.fixed], device=dev), cache=self.cache, use_cache=True)
        self.ids = {n: torch.zeros(1, n, dtype=torch.long, device=dev) for n in self.lengths}
        self.stats: Dict[str, int] = {"fast": 0, "fallback": 0}

        def forward(ids):
            return self.body(input_ids=ids, cache=self.cache, use_cache=True).last_hidden_state

        self.forward = torch.compile(forward, mode="reduce-overhead", dynamic=False) if compile else forward

    def _rewind(self):
        for layer in self.cache.layers:
            layer.cumulative_length.fill_(len(self.fixed))

    @torch.no_grad()
    def log_policy(self, prefix: List[int], query) -> torch.Tensor:
        """``[width]`` log-probabilities over the query's options, as ``PromptPolicy.log_policy(prefix, [query])[0]``."""
        r = len(self.fixed)
        tokens = prefix + self.llm.encode_query(query)
        rest = tokens[r:]
        n = next((m for m in self.lengths if m >= len(rest)), None)
        if tokens[:r] != self.fixed or n is None or not rest:
            self.stats["fallback"] += 1
            return self.llm.log_policy(prefix, [query])[0]
        self.stats["fast"] += 1
        ids = self.ids[n]
        ids.zero_()
        ids[0, : len(rest)] = torch.tensor(rest, device=ids.device)
        self._rewind()
        h = self.forward(ids)[0, len(rest) - 1].clone()  # the graph's output buffer is reused by the next replay
        opt = self.llm.option_ids(query).to(h.device)
        logits = (self.head.weight[opt] @ h).float()
        if getattr(self.head, "bias", None) is not None:
            logits = logits + self.head.bias[opt].float()
        legal = self.llm.option_legal(query).to(h.device)
        return torch.log_softmax((logits / self.llm.temperature).masked_fill(~legal, float("-inf")), -1)
