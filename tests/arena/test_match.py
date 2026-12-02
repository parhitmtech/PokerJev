from pokerlab.agents.baselines import CallingStation, Maniac, RandomAgent
from pokerlab.arena.cli import run_named_match
from pokerlab.arena.match import run_match


def test_duplicate_cancels_card_luck_for_identical_deterministic_agents():
    """Two copies of a deterministic agent: each pair replays the same hand from both seats, so every pair nets 0."""
    r = run_match(CallingStation(), CallingStation(), pairs=200, seed=1)
    assert all(x == 0 for x in r.pair_results)
    assert r.bb100 == 0


def test_same_seed_same_result():
    a = run_match(RandomAgent(), Maniac(), pairs=100, seed=4)
    b = run_match(RandomAgent(), Maniac(), pairs=100, seed=4)
    assert a.pair_results == b.pair_results


def test_result_does_not_depend_on_worker_count():
    one = run_named_match("random", "maniac", pairs=60, seed=2, workers=1)
    three = run_named_match("random", "maniac", pairs=60, seed=2, workers=3)
    assert one.pair_results == three.pair_results


def test_calling_station_beats_random_significantly():
    r = run_match(CallingStation(), RandomAgent(), pairs=400, seed=0)
    assert r.significant and r.bb100 > 0
