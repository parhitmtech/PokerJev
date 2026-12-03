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

    def token_id(self, text: str) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{text!r} is {len(ids)} tokens for this tokenizer; need exactly one")
        return ids[0]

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


class PromptPolicy:
    """The shared readout: a prefix run once, then queries that each end where the answer starts, scored over a
    fixed-width set of option tokens. Subclasses say how a query is encoded (``encode_query``) and which tokens are
    its options (``option_ids``, ``option_legal``, each ``[width]``)."""

    model = None
    chunk = 96
    temperature = 1.0

    def encode_query(self, query) -> List[int]:
        raise NotImplementedError

    def option_ids(self, query) -> torch.Tensor:
        raise NotImplementedError

    def option_legal(self, query) -> torch.Tensor:
        raise NotImplementedError

    def prefix_for(self, example) -> List[int]:
        raise NotImplementedError

    # Inference only: keep the last prefix's keys and values, and reuse them for the leading tokens a new prefix shares
    # with it. Every prompt starts with the same rules, so a call on a new board runs only the board's few tokens, and
    # a call on the same board runs none. Off by default: in training the weights change between calls.
    reuse_prefix = False
    _kv_ids: List[int] = []
    _kv = None

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _prefix_kv(self, body, prefix: List[int]):
        """The prefix's keys and values per layer, each ``[1, heads, len(prefix), dim]``."""
        from transformers import DynamicCache

        dev = self.device
        shared = 0
        if self.reuse_prefix and self._kv is not None:
            for a, b in zip(self._kv_ids, prefix):
                if a != b:
                    break
                shared += 1
            shared = min(shared, len(prefix) - 1)  # always run at least the last token
        if shared:
            past = DynamicCache(ddp_cache_data=[(k[:, :, :shared], v[:, :, :shared]) for k, v in self._kv],
                                config=getattr(self.model, "config", None))
            out = body(input_ids=torch.tensor([prefix[shared:]], device=dev), cache=past, use_cache=True)
        else:
            out = body(input_ids=torch.tensor([prefix], device=dev), use_cache=True)
        kv = [(layer.keys, layer.values) for layer in out.cache.layers]
        if self.reuse_prefix:
            self._kv_ids, self._kv = list(prefix), kv
        return kv

    def log_policy(self, prefix: List[int], queries: Sequence) -> torch.Tensor:
        """``[Q, width]`` float32 log-probabilities over each query's options, after the given prefix; ``-inf`` for
        illegal ones. Differentiable when grad is enabled."""
        from transformers import DynamicCache

        body, head = _backbone(self.model)
        dev = self.device
        kv = self._prefix_kv(body, prefix)
        p = len(prefix)
        results = []
        for start in range(0, len(queries), self.chunk):
            part = queries[start: start + self.chunk]
            seqs = [self.encode_query(x) for x in part]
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
            opt = torch.stack([self.option_ids(x) for x in part]).to(dev)  # [q, width]
            legal = torch.stack([self.option_legal(x) for x in part]).to(dev)
            logits = torch.einsum("qh,qah->qa", h, head.weight[opt]).float()
            if getattr(head, "bias", None) is not None:
                logits = logits + head.bias[opt].float()
            logits = (logits / self.temperature).masked_fill(~legal, float("-inf"))
            results.append(torch.log_softmax(logits, -1))
        return torch.cat(results)

    @torch.no_grad()
    def calibrate_temperature(self, examples, target: float = 0.5, low: float = 1.0, high: float = 100.0) -> float:
        """The temperature at which the policy's mean entropy over ``examples``' decisions is ``target`` times the
        maximum (``log`` of the number of legal actions). Sets and returns it. ``examples`` have ``queries`` and
        ``legal``, and ``prefix_for`` gives their prefix."""
        saved, self.temperature = self.temperature, 1.0
        logps, legals = [], []
        for ex in examples:
            logps.append(self.log_policy(self.prefix_for(ex), ex.queries).cpu())
            legals.append(ex.legal)
        self.temperature = saved
        logp, legal = torch.cat(logps), torch.cat(legals)
        logits = logp.masked_fill(~legal, 0.0)
        max_entropy = legal.float().sum(-1).log().clamp_min(1e-9)

        def ratio(t):
            lp = torch.log_softmax((logits / t).masked_fill(~legal, float("-inf")), -1).masked_fill(~legal, 0.0)
            h = -(lp.exp() * lp).sum(-1)
            several = legal.sum(-1) > 1
            return float((h / max_entropy)[several].mean())

        lo, hi = low, high
        if ratio(lo) >= target:
            self.temperature = lo
            return lo
        for _ in range(40):  # bisection in log space; the entropy rises with the temperature
            mid = (lo * hi) ** 0.5
            lo, hi = (mid, hi) if ratio(mid) < target else (lo, mid)
        self.temperature = hi
        return hi


class LeducLLM(PromptPolicy):
    """A language model's strategy for Leduc. Queries are ``(decision node, card)``; cards of the same rank give
    the same prompt and are computed once. Options are the three action codes (fold, call, raise)."""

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

    def query_ids(self, node: int, card: int) -> List[int]:
        key = (node, self.game.rank(card))
        if key not in self._query_ids:
            self._query_ids[key] = self.codec.query_ids(query_text(self.game, node, card))
        return self._query_ids[key]

    def prefix_ids(self, hands, indices: Sequence[int]) -> List[int]:
        return self.codec.prefix_ids(prefix_text(self.game, hands, indices))

    def encode_query(self, query) -> List[int]:
        return self.query_ids(*query)

    def option_ids(self, query) -> torch.Tensor:
        return self.word_ids[query[0]]

    def option_legal(self, query) -> torch.Tensor:
        return self.legal[query[0]]

    def prefix_for(self, example) -> List[int]:
        return self.prefix_ids(example.hands, example.indices)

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


class RiverLLM(PromptPolicy):
    """A language model's strategy on hold'em river spots. Queries are ``(pot, stack, node, hand)``; the prefix is
    the board's (``river_text.prefix_text``). Options are the lettered actions, up to six."""

    WIDTH = 6

    def __init__(self, model, codec, chunk: int = 96, temperature: float = 1.0):
        from pokerjev.llm.river_text import LETTERS

        self.model, self.codec, self.chunk, self.temperature = model, codec, chunk, temperature
        self.letters = torch.tensor([codec.token_id(c) for c in LETTERS[: self.WIDTH]])
        self._query_ids: Dict[tuple, List[int]] = {}

    def encode_query(self, query) -> List[int]:
        from pokerjev.llm.river_text import query_text

        pot, stack, node, hand = query
        key = (pot, stack, node, tuple(sorted(hand)))
        if key not in self._query_ids:
            self._query_ids[key] = self.codec.query_ids(query_text(pot, stack, node, hand))
        return self._query_ids[key]

    def option_ids(self, query) -> torch.Tensor:
        return self.letters

    def option_legal(self, query) -> torch.Tensor:
        from pokerjev.llm.river_text import tree

        pot, stack, node, _ = query
        n = len(tree(pot, stack).decision_nodes[node].actions)
        return torch.arange(self.WIDTH) < n

    def prefix_for(self, example) -> List[int]:
        from pokerjev.llm.river_text import prefix_text

        return self.codec.prefix_ids(prefix_text(example.board, example.pot, example.stack))

