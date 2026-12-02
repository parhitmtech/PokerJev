"""The original project's trained agent (``checkpoints/legacy/strategy_model.pth``), wrapped as an ``Agent``."""

from __future__ import annotations

import torch

from pokerjev.agents.base import Agent
from pokerjev.hands.strength import HandStrengthEvaluator
from pokerjev.models.legacy_v1 import load_legacy_strategy


class LegacyNetAgent(Agent):
    """
    guidance_weight: weight of the hand-tier prior blended into the network's action probabilities.
        0.2 is what the original play mode (``main.py``) used; 0.0 measures the network alone.
    deterministic: pick the most likely action (the original play mode) instead of sampling.
    original_equity_feature: compute the equity input the way it was computed in training (kicker-blind, see
        ``EquityCalculatorGPU``). The network learned on that feature, so this is how it is measured by default.
    """

    def __init__(
        self,
        guidance_weight: float = 0.2,
        deterministic: bool = True,
        name: str | None = None,
        net=None,
        original_equity_feature: bool = True,
    ):
        self.net = net if net is not None else load_legacy_strategy()
        self.original_equity_feature = original_equity_feature
        self.guidance_weight = guidance_weight
        self.deterministic = deterministic
        self.name = name or f"legacy(g={guidance_weight},{'argmax' if deterministic else 'sample'})"

    def reset(self, seed: int) -> None:
        torch.manual_seed(seed)

    @torch.no_grad()
    def act(self, game, player_id):
        game.equity_calculator.kicker_aware = not self.original_equity_feature
        state = game.get_game_state(player_id)
        legal = state.pop("legal_actions")
        batch = {k: v.unsqueeze(0) for k, v in state.items()}
        guidance = None
        if self.guidance_weight > 0:
            tier, _ = game.get_hand_tier(player_id)
            guidance = HandStrengthEvaluator.get_tier_guidance(tier, legal)
        action, amount, _ = self.net.get_action(
            batch, legal, deterministic=self.deterministic, tier_guidance=guidance, guidance_weight=self.guidance_weight
        )
        return action, amount
