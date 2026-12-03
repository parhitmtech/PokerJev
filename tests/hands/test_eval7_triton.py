"""The Triton kernel must give exactly eval7's (and the reference's) scores.

On a machine without a GPU the kernel runs in Triton's interpreter (``TRITON_INTERPRET=1``), so CI checks the
kernel's logic everywhere and the GPU job checks it compiled.
"""

import os
import random

import pytest
import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")  # Triton reads this when it is imported
triton = pytest.importorskip("triton")

from pokerjev.hands import eval7, eval7_triton  # noqa: E402
from tests.conftest import cards  # noqa: E402
from tests.hands.test_eval7 import EDGE_CASES  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DECK = [(s, r) for s in range(4) for r in range(13)]


@pytest.mark.parametrize("n", [5, 6, 7])
def test_kernel_matches_reference(n):
    rng = random.Random(100 + n)
    hands = [rng.sample(DECK, n) for _ in range(1500)] + [cards(h)[:n] for h in EDGE_CASES]
    ids = torch.tensor([eval7.ids_from_pairs(h) for h in hands], device=DEVICE)
    got = eval7_triton.evaluate(ids, block=512).cpu().tolist()
    assert got == [eval7.reference_score(h) for h in hands]


def test_kernel_matches_torch_on_a_large_batch_with_a_partial_block():
    g = torch.Generator().manual_seed(1)
    ids = torch.rand(10_001, 52, generator=g).argsort(dim=1)[:, :7].to(DEVICE)
    assert torch.equal(eval7_triton.evaluate(ids, block=1024).cpu(), eval7.evaluate(ids.cpu()))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.int32, torch.int64])
def test_every_integer_type_gives_the_same_scores(dtype):
    g = torch.Generator().manual_seed(2)
    ids = torch.rand(3_000, 52, generator=g).argsort(dim=1)[:, :7]
    want = eval7.evaluate(ids)
    assert torch.equal(eval7_triton.evaluate(ids.to(dtype).to(DEVICE), block=512).cpu(), want)
