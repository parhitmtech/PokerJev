"""Evaluate every one of the C(52,7) = 133,784,560 seven-card hands and check the totals against known values.

Two checks, both exact:
* the number of hands in each category (high card .. straight flush) matches the published counts;
* the number of distinct scores is 4,824, the number of distinct 7-card hand values.

    python scripts/bench/enumerate_7card.py                  # CPU, about a minute
    python scripts/bench/enumerate_7card.py --device cuda    # GPU
    python scripts/bench/enumerate_7card.py --backend triton --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from pokerjev.hands import eval7

EXACT = [23_294_460, 58_627_800, 31_433_400, 6_461_620, 6_180_020, 4_047_644, 3_473_184, 224_848, 41_584]
NAMES = ["High Card", "Pair", "Two Pair", "Trips", "Straight", "Flush", "Full House", "Quads", "Straight Flush"]
DISTINCT_7CARD_VALUES = 4_824


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--backend", choices=["torch", "triton"], default="torch")
    ap.add_argument("--json", help="write the result here")
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.backend == "triton":
        from pokerjev.hands.eval7_triton import evaluate as evaluate_fn
    else:
        evaluate_fn = eval7.evaluate

    counts = torch.zeros(9, dtype=torch.long, device=device)
    seen = torch.zeros(1 << 24, dtype=torch.bool, device=device)
    total = 0
    suffixes = {}  # j -> all 5-card combinations of the cards above j
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for j in range(1, 47):
        if j not in suffixes:
            suffixes[j] = torch.combinations(torch.arange(j + 1, 52, device=device), r=5)
        rest = suffixes.pop(j)
        n = rest.shape[0]
        for i in range(j):
            hands = torch.cat([torch.tensor([i, j], device=device).expand(n, 2), rest], dim=1)
            score = evaluate_fn(hands)
            counts += torch.bincount(eval7.category(score).long(), minlength=9)
            seen[score.long()] = True
            total += n
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    counts = counts.tolist()
    distinct = int(seen.sum())
    ok = total == sum(EXACT) and counts == EXACT and distinct == DISTINCT_7CARD_VALUES
    for name, got, want in zip(NAMES, counts, EXACT):
        print(f"{name:15s} {got:>12,} {'ok' if got == want else f'EXPECTED {want:,}'}")
    print(f"distinct scores {distinct:>12,} {'ok' if distinct == DISTINCT_7CARD_VALUES else f'EXPECTED {DISTINCT_7CARD_VALUES:,}'}")
    print(f"{total:,} hands in {seconds:.1f} s on {device} ({args.backend}): {total / seconds / 1e6:.1f} M hands/s")
    print("PASS" if ok else "FAIL")
    if args.json:
        name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        with open(args.json, "w") as f:
            json.dump({"backend": args.backend, "device": name, "hands": total, "seconds": seconds,
                       "counts": counts, "distinct": distinct, "pass": ok}, f, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
