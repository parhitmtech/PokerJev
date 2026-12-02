"""The network architecture of the shipped checkpoints (``checkpoints/legacy/*.pth``).

Those checkpoints were trained with the ``main`` branch's networks (64/64/128-wide encoders, hidden size 512), not with
the 4096-wide networks in ``strategy_net.py`` / ``value_net.py``. This module reproduces that architecture exactly so
the checkpoints load with ``strict=True``. The action-selection logic is shared with ``PokerStrategyNetwork``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from pokerjev.models.strategy_net import PokerStrategyNetwork

CHECKPOINT_DIR = Path(__file__).resolve().parents[3] / "checkpoints" / "legacy"


def _encoders(position_slots: int) -> dict:
    return {
        "hole_cards_encoder": nn.Sequential(nn.Linear(52, 64), nn.ReLU(), nn.Dropout(0.2)),
        "community_cards_encoder": nn.Sequential(nn.Linear(52, 64), nn.ReLU(), nn.Dropout(0.2)),
        "betting_history_encoder": nn.Sequential(nn.Linear(100, 128), nn.ReLU(), nn.Dropout(0.2)),
        "position_encoder": nn.Embedding(position_slots, 32),
    }


def _features(net: nn.Module, s: dict) -> torch.Tensor:
    return torch.cat(
        [
            net.hole_cards_encoder(s["hole_cards"]),
            net.community_cards_encoder(s["community_cards"]),
            net.betting_history_encoder(s["betting_history"]),
            net.position_encoder(s["position"]).squeeze(1),
            s["pot_stack_info"],
        ],
        dim=-1,
    )


class LegacyStrategyNetV1(nn.Module):
    def __init__(self, hidden_size: int = 512, num_players: int = 2):
        super().__init__()
        for name, module in _encoders(num_players).items():
            setattr(self, name, module)
        d = 64 + 64 + 128 + 32 + 5
        self.main_network = nn.Sequential(
            nn.Linear(d, hidden_size), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(),
        )
        self.action_head = nn.Linear(hidden_size // 2, 3)
        self.bet_size_head = nn.Linear(hidden_size // 2, 10)

    def forward(self, s):
        h = self.main_network(_features(self, s))
        return F.softmax(self.action_head(h), dim=-1), F.softmax(self.bet_size_head(h), dim=-1)

    get_action = PokerStrategyNetwork.get_action


class LegacyValueNetV1(nn.Module):
    def __init__(self, hidden_size: int = 512, position_slots: int = 512):
        # main's value net defaulted num_players=512, so its position table has 512 rows; only rows 0 and 1 are used.
        super().__init__()
        for name, module in _encoders(position_slots).items():
            setattr(self, name, module)
        d = 64 + 64 + 128 + 32 + 5
        self.value_network = nn.Sequential(
            nn.Linear(d, hidden_size), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, s):
        return self.value_network(_features(self, s)).squeeze(-1)


def load_legacy_strategy(path: str | Path | None = None) -> LegacyStrategyNetV1:
    path = Path(path) if path else CHECKPOINT_DIR / "strategy_model.pth"
    net = LegacyStrategyNetV1()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return net.eval()


def load_legacy_value(path: str | Path | None = None) -> LegacyValueNetV1:
    path = Path(path) if path else CHECKPOINT_DIR / "value_model.pth"
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = LegacyValueNetV1(position_slots=state["position_encoder.weight"].shape[0])
    net.load_state_dict(state, strict=True)
    return net.eval()
