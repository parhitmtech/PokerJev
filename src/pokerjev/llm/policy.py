"""A causal language model as a Leduc strategy, read out exactly.

At a decision the model is asked for one word. Its strategy there is the next-token distribution restricted to the
legal action words, at a temperature: ``pi(a) ∝ exp(logit(word(a)) / temperature)``. (An instruction-tuned model is
nearly certain of its answer at temperature 1, so every sampled answer is the same and a policy gradient has nothing
to compare; ``calibrate_temperature`` picks one that leaves room to explore.) No sampling or parsing is involved, so a model's whole
strategy (every decision node, every card) can be read out and scored by the solver like any other method.

**Shared prefix.** The rules and the history are the same for every decision against one history. The prefix is run
once; its keys and values are copied for each query, and only the short query part is run per decision. Only the
hidden state at each query's last token goes through the output layer, and only for the five action words.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from pokerjev.llm.leduc_text import WORDS, legal_words, prefix_text, query_text
from pokerjev.solvers.limit_games import LimitGame

MARK = "\u0000QUERY\u0000"


class ChatCodec:
    """Turns prompt text into token ids with a chat template: ``prefix_ids(prefix)`` + ``query_ids(query)`` is the
    full prompt, ending where the assistant's answer starts."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        try:
            template = tokenizer.apply_chat_template([{"role": "user", "content": MARK}], tokenize=False,
                                                     add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            template = tokenizer.apply_chat_template([{"role": "user", "content": MARK}], tokenize=False,
                                                     add_generation_prompt=True)
        self.head, self.tail = template.split(MARK)
        self.word_ids = {}
        for w in WORDS:
            ids = tokenizer.encode(w, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"the action word {w!r} is {len(ids)} tokens for this tokenizer; need exactly one")
            self.word_ids[w] = ids[0]

    def _encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prefix_ids(self, text: str) -> List[int]:
        return self._encode(self.head + text)

    def query_ids(self, text: str) -> List[int]:
        return self._encode(text + self.tail)


def _backbone(model):
    """The transformer body and output layer of a causal LM, with or without a PEFT wrapper (LoRA layers are
    injected in place, so calling the body applies them)."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return m.model, m.lm_head


class LeducLLM:
    """A language model's strategy for Leduc. Queries are ``(decision node, card)``; cards of the same rank give
    the same prompt and are computed once."""

    def __init__(self, model, codec, game: LimitGame, chunk: int = 96, temperature: float = 1.0):
        self.model, self.codec, self.game, self.chunk = model, codec, game, chunk
        self.temperature = temperature
        self.nodes = game.decision_nodes
        self._query_ids: Dict[Tuple[int, int], List[int]] = {}
        # Per node: the three action-code slots' word ids (padding with any id) and the legal mask.
        word_ids, legal = [], []
        for node in self.nodes:
            ids, mask = [0, 0, 0], [False, False, False]
            for code, word in legal_words(node):
                ids[code], mask[code] = codec.word_ids[word], True
            word_ids.append(ids)
            legal.append(mask)
        self.word_ids = torch.tensor(word_ids)
        self.legal = torch.tensor(legal)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def query_ids(self, node: int, card: int) -> List[int]:
        key = (node, self.game.rank(card))
        if key not in self._query_ids:
            self._query_ids[key] = self.codec.query_ids(query_text(self.game, node, card))
        return self._query_ids[key]

    def prefix_ids(self, hands, indices: Sequence[int]) -> List[int]:
        return self.codec.prefix_ids(prefix_text(self.game, hands, indices))

    def log_policy(self, prefix: List[int], queries: Sequence[Tuple[int, int]]) -> torch.Tensor:
        """``[Q, 3]`` float32 log-probabilities by action code (fold, call, raise) at each ``(node, card)`` query,
        after the given prefix; ``-inf`` for illegal actions. Differentiable when grad is enabled."""
        from transformers import DynamicCache

        body, head = _backbone(self.model)
        dev = self.device
        out = body(input_ids=torch.tensor([prefix], device=dev), use_cache=True)
        kv = [(layer.keys, layer.values) for layer in out.cache.layers]
        p = len(prefix)
        results = []
        for start in range(0, len(queries), self.chunk):
            part = queries[start: start + self.chunk]
            seqs = [self.query_ids(n, c) for n, c in part]
            q, longest = len(part), max(len(s) for s in seqs)
            ids = torch.zeros(q, longest, dtype=torch.long)
            mask = torch.zeros(q, p + longest, dtype=torch.long)
            mask[:, :p] = 1
            for i, s in enumerate(seqs):
                ids[i, : len(s)] = torch.tensor(s)
                mask[i, p: p + len(s)] = 1
            cache = DynamicCache(ddp_cache_data=[(k.repeat_interleave(q, 0), v.repeat_interleave(q, 0)) for k, v in kv],
                                 config=getattr(self.model, "config", None))
            hidden = body(input_ids=ids.to(dev), attention_mask=mask.to(dev), cache=cache).last_hidden_state
            last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
            h = hidden[torch.arange(q, device=dev), last]  # [q, H]
            node = torch.tensor([n for n, _ in part])
            w = head.weight[self.word_ids[node].to(dev)]  # [q, 3, H]
            logits = torch.einsum("qh,qah->qa", h, w).float()
            if getattr(head, "bias", None) is not None:
                logits = logits + head.bias[self.word_ids[node].to(dev)].float()
            logits = (logits / self.temperature).masked_fill(~self.legal[node].to(dev), float("-inf"))
            results.append(torch.log_softmax(logits, -1))
        return torch.cat(results)

    @torch.no_grad()
    def strategy(self, prefix: List[int]) -> List[torch.Tensor]:
        """The whole strategy after a prefix: per decision node ``[cards, actions]`` (float64, node action order)."""
        game = self.game
        ranks = range(game.ranks)
        queries = [(i, r * game.suits) for i in range(len(self.nodes)) for r in ranks]
        probs = self.log_policy(prefix, queries).exp().double().view(len(self.nodes), game.ranks, 3).cpu()
        tables = []
        for i, node in enumerate(self.nodes):
            by_rank = probs[i][:, [code for code, _ in legal_words(node)]]  # [ranks, actions]
            tables.append(by_rank.repeat_interleave(game.suits, 0))
        return tables

    @torch.no_grad()
    def calibrate_temperature(self, examples, target: float = 0.5, low: float = 1.0, high: float = 100.0) -> float:
        """The temperature at which the policy's mean entropy over ``examples``' decisions is ``target`` times the
        maximum (``log`` of the number of legal actions). Sets and returns it."""
        saved, self.temperature = self.temperature, 1.0
        logps, legals = [], []
        for ex in examples:
            logps.append(self.log_policy(self.prefix_ids(ex.hands, ex.indices), ex.queries).cpu())
            legals.append(ex.legal)
        self.temperature = saved
        logp, legal = torch.cat(logps), torch.cat(legals)
        logits = logp.masked_fill(~legal, 0.0)
        max_entropy = legal.float().sum(-1).log()

        def ratio(t):
            lp = torch.log_softmax((logits / t).masked_fill(~legal, float("-inf")), -1).masked_fill(~legal, 0.0)
            h = -(lp.exp() * lp).sum(-1)
            return float((h / max_entropy).mean())

        lo, hi = low, high
        if ratio(lo) >= target:
            self.temperature = lo
            return lo
        for _ in range(40):  # bisection in log space; the entropy rises with the temperature
            mid = (lo * hi) ** 0.5
            lo, hi = (mid, hi) if ratio(mid) < target else (lo, mid)
        self.temperature = hi
        return hi

    def policy_at(self, device):
        """For ``opponents.train.evaluate_policies``: the strategy after the first ``n`` hands of each history."""

        def at(history, context, n):
            e = context.shape[0]
            k = history.cards.shape[0] // e
            memo = {}  # identical prompts (every history at n = 0) are read out once

            def strategy(prefix):
                key = tuple(prefix)
                if key not in memo:
                    memo[key] = self.strategy(prefix)
                return memo[key]

            per_episode = [strategy(self.prefix_ids(history, range(i * k, i * k + n))) for i in range(e)]
            return [torch.stack([s[d] for s in per_episode]).to(device) for d in range(len(self.nodes))]

        return at
