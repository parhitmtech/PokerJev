"""An in-context opponent model: a transformer that reads the hands played so far against an unknown opponent and
outputs a strategy for the next decision.

**Tokens.** Every past hand is one 46-number token, from the learner's point of view:

| Positions | Content |
|---|---|
| 0 | the learner's seat |
| 1-3 | the learner's card rank (one-hot) |
| 4-6, 7 | the opponent's card rank and a "revealed" flag; only at a showdown, otherwise zero |
| 8-10, 11 | the board card's rank and a "dealt" flag |
| 12-43 | eight action slots of four numbers each: "the learner acted", then fold/call/raise one-hot |
| 44 | the learner's chips won, divided by 13 (the largest possible pot share) |
| 45 | 1 for a past hand, 0 for a query |

A *query* (a decision to make) uses the same layout: the hand so far, the learner's card, and zero for anything not
yet known.

**Network.** The encoder self-attends over the past hands (plus one learned "no history yet" token), and each query
cross-attends to the result. Queries are independent of one another, so one encoding answers any number of
decisions. Reading out a whole strategy, every decision node with every card, costs one encoder pass.

**Output.** Log-probabilities over fold, call and raise (in that order, by action code), with illegal actions
masked.
"""

from __future__ import annotations

import re
from functools import lru_cache

import torch
import torch.nn as nn

from pokerjev.opponents.simulate import ACTION_CODE, Hands
from pokerjev.solvers.limit_games import LimitGame

TOKEN_DIM = 46
MAX_SLOTS = 8


def _ranks(cards: torch.Tensor, game: LimitGame) -> torch.Tensor:
    return cards // game.suits


def hand_tokens(hands: Hands, game: LimitGame) -> torch.Tensor:
    """``[G, 46]`` tokens for played hands, from each hand's learner seat."""
    g = hands.cards.shape[0]
    dev = hands.cards.device
    ar = torch.arange(g, device=dev)
    seat = hands.learner_seat
    f = torch.zeros(g, TOKEN_DIM, device=dev)
    f[:, 0] = seat.float()
    f[ar, 1 + _ranks(hands.cards[ar, seat], game)] = 1
    revealed = hands.showdown.float()
    f[ar, 4 + _ranks(hands.cards[ar, 1 - seat], game)] = revealed
    f[:, 7] = revealed
    dealt = hands.board_dealt.float()
    f[ar, 8 + _ranks(hands.board, game)] = dealt
    f[:, 11] = dealt
    for j in range(MAX_SLOTS):
        valid = hands.actions[:, j] >= 0
        base = 12 + 4 * j
        f[:, base] = (valid & (hands.actors[:, j] == seat)).float()
        f[ar[valid], base + 1 + hands.actions[valid, j]] = 1
    won = torch.where(seat == 0, hands.payoff0, -hands.payoff0)
    f[:, 44] = won.float() / 13
    f[:, 45] = 1
    return f


@lru_cache(maxsize=None)
def query_templates(game: LimitGame) -> tuple:
    """Per decision node: a ``[46]`` token without the card, the acting seat, and the ``[3]`` legal-action mask."""
    templates, seats, legal = [], [], []
    for node in game.decision_nodes:
        f = torch.zeros(TOKEN_DIM)
        f[0] = node.player
        if node.board is not None:
            f[8 + game.rank(node.board)] = 1
            f[11] = 1
        rounds = re.split(r"/\d+:", node.history)
        j = 0
        for actions in rounds:
            for k, a in enumerate(actions):
                actor = k % 2
                f[12 + 4 * j] = float(actor == node.player)
                f[12 + 4 * j + 1 + ACTION_CODE[a]] = 1
                j += 1
        templates.append(f)
        seats.append(node.player)
        mask = torch.zeros(3, dtype=torch.bool)
        for a in node.actions:
            mask[ACTION_CODE[a]] = True
        legal.append(mask)
    return torch.stack(templates), torch.tensor(seats), torch.stack(legal)


def query_tokens(game: LimitGame, node_index: torch.Tensor, card: torch.Tensor):
    """Tokens ``[..., 46]`` and legal masks ``[..., 3]`` for decisions (node, the acting learner's card)."""
    templates, _, legal = query_templates(game)
    templates, legal = templates.to(node_index.device), legal.to(node_index.device)
    f = templates[node_index].clone()
    f.scatter_(-1, (1 + _ranks(card, game)).unsqueeze(-1), 1.0)
    return f, legal[node_index]


class CrossBlock(nn.Module):
    """Queries attend to the encoded history, then a feed-forward layer; pre-norm residuals."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, q, memory, memory_pad):
        h = self.norm1(q)
        q = q + self.attn(h, memory, memory, key_padding_mask=memory_pad, need_weights=False)[0]
        return q + self.ff(self.norm2(q))


class OpponentModel(nn.Module):
    def __init__(self, d: int = 128, heads: int = 4, encoder_layers: int = 3, decoder_layers: int = 2,
                 max_hands: int = 128, dropout: float = 0.0):
        super().__init__()
        self.max_hands = max_hands
        self.embed = nn.Linear(TOKEN_DIM, d)
        self.position = nn.Parameter(torch.zeros(max_hands, d))
        self.empty = nn.Parameter(torch.zeros(1, 1, d))  # the "no history yet" token, always present
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, encoder_layers, enable_nested_tensor=False)
        self.decoder = nn.ModuleList(CrossBlock(d, heads, dropout) for _ in range(decoder_layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))
        nn.init.normal_(self.position, std=0.02)
        nn.init.normal_(self.empty, std=0.02)

    def encode(self, context: torch.Tensor, length: torch.Tensor):
        """``context [B, H, 46]`` of which the first ``length[b]`` hands are real -> memory and its padding mask."""
        b, h, _ = context.shape
        x = self.embed(context) + self.position[:h]
        x = torch.cat([self.empty.expand(b, 1, -1), x], dim=1)
        pad = torch.arange(h + 1, device=context.device).unsqueeze(0) > length.unsqueeze(1)  # keep the empty token
        return self.encoder(x, src_key_padding_mask=pad), pad

    def decide(self, memory, pad, queries: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """``queries [B, Q, 46]`` -> log-probabilities ``[B, Q, 3]`` (illegal actions at -inf)."""
        q = self.embed(queries)
        for block in self.decoder:
            q = block(q, memory, pad)
        logits = self.out(q).masked_fill(~legal, float("-inf"))
        return torch.log_softmax(logits, dim=-1)

    def forward(self, context, length, queries, legal):
        memory, pad = self.encode(context, length)
        return self.decide(memory, pad, queries, legal)
