"""The batched river solver must reproduce the single-board solver exactly, board by board."""

import pytest
import torch

from pokerjev.solvers.cfr import CFRPlus, expected_value, exploitability
from pokerjev.solvers.river import RiverGame
from pokerjev.solvers.river_batch import RiverBatch

BOARDS = [["Ks", "9d", "5h", "2c", "2s"], ["Qh", "Jh", "Th", "2c", "3d"]]


def test_batch_matches_single_board_solver_exactly():
    batch = RiverBatch(BOARDS, pot=100, stack=400)
    sb = CFRPlus(batch)
    sb.iterate(20)
    eb, vb = exploitability(batch, sb.average()), expected_value(batch, sb.average())
    for k, board in enumerate(BOARDS):
        game = RiverGame(board, pot=100, stack=400)
        s = CFRPlus(game)
        s.iterate(20)
        assert float(eb[k]) == pytest.approx(exploitability(game, s.average()), rel=1e-9)
        assert float(vb[k]) == pytest.approx(expected_value(game, s.average()), rel=1e-9)


def test_batch_with_ranges_solves_the_polarized_toy():
    toy = ({"Qc7d": 1.0}, {"AhKh": 1.0, "4c5c": 1.0})
    batch = RiverBatch([BOARDS[1]], pot=100, stack=100, ranges=[toy], bet_fractions=(1.0,), allin=False, max_raises=1)
    s = CFRPlus(batch)
    s.iterate(500)
    assert float(expected_value(batch, s.average())[0]) == pytest.approx(-25, abs=0.5)


def test_hands_using_a_board_card_are_inert():
    batch = RiverBatch(BOARDS, pot=100, stack=400)
    assert batch.valid.sum(1).tolist() == [1081, 1081]
    invalid = ~batch.valid[0]
    assert batch.r0[0][invalid].abs().sum() == 0
    assert batch.weight[0][invalid].abs().sum() == 0
    assert batch.weight[0][:, invalid].abs().sum() == 0


def test_float32_stays_close_to_float64():
    """CFR+ amplifies rounding differences across iterations, and how far depends on the machine's summation order
    (0.26% apart on SOL, closer on a laptop). What matters is the gap in chips: under 0.05% of the 100-chip pot."""
    e = {}
    for dtype in (torch.float32, torch.float64):
        batch = RiverBatch(BOARDS, pot=100, stack=400, dtype=dtype)
        s = CFRPlus(batch)
        s.iterate(40)
        e[dtype] = exploitability(batch, s.average())
    assert (e[torch.float32].double() - e[torch.float64]).abs().max() < 0.05
