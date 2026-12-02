import pytest

from pokerjev.agents.legacy import LegacyNetAgent
from pokerjev.arena.match import run_match
from pokerjev.models.legacy_v1 import CHECKPOINT_DIR, load_legacy_strategy, load_legacy_value

pytestmark = pytest.mark.skipif(not (CHECKPOINT_DIR / "strategy_model.pth").exists(), reason="no legacy checkpoint")


def test_checkpoints_load_strictly():
    assert sum(p.numel() for p in load_legacy_strategy().parameters()) == 567_629
    assert sum(p.numel() for p in load_legacy_value().parameters()) == 564_545


def test_legacy_agent_plays_legal_complete_hands():
    net = load_legacy_strategy()
    a = LegacyNetAgent(guidance_weight=0.2, deterministic=True, net=net)
    b = LegacyNetAgent(guidance_weight=0.0, deterministic=False, net=net)
    r = run_match(a, b, pairs=10, seed=0)  # play_hand raises on any illegal action or unfinished hand
    assert r.hands == 20
