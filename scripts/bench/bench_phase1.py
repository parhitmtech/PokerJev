"""Phase 1 benchmarks: hand evaluators and game engines, in hands per second.

    python scripts/bench/bench_phase1.py --device cpu  --out results/phase1/bench_cpu.json
    python scripts/bench/bench_phase1.py --device cuda --out results/phase1/bench_a100.json

Evaluators score random 7-card hands; timings exclude generating the hands. Engines play complete hands under a
uniformly random legal policy (raise sizes drawn from a fixed list, so some hands go all-in), from dealing to
payouts. GPU timings synchronize before reading the clock and take the best of several repetitions after a warm-up.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time

import torch

from pokerjev.engine.batched import BatchedHoldem
from pokerjev.engine.cards import Deck
from pokerjev.engine.game import PokerGame
from pokerjev.hands import eval7, reference
from pokerjev.hands.evaluator_torch import HandEvaluatorGPU

AMOUNTS = [10, 20, 40, 100, 300, 1000]


def timed(fn, device, reps=5, warmup=1):
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(reps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


def bench_evaluators(device, sizes):
    rows = []
    g = torch.Generator().manual_seed(0)
    for n in sizes:
        hands = torch.rand(n, 52, generator=g).argsort(dim=1)[:, :7].to(device)

        def add(name, fn, count, batch, reps=5):
            s = timed(fn, device, reps=reps)
            rows.append({"evaluator": name, "batch": batch, "seconds": s, "hands_per_s": count / s})
            print(f"  {name:26s} batch {batch:>10,}: {count / s / 1e6:10.3f} M hands/s", flush=True)

        if n <= 4096:  # pure Python: one hand at a time
            pairs = [[(c // 13, c % 13) for c in row] for row in hands[:2000].tolist()]
            add("reference (python)", lambda p=pairs: [reference.score(h) for h in p], len(pairs), n, reps=1)
        if n <= 1 << 20:
            legacy = HandEvaluatorGPU(device=device)
            sr = torch.stack([hands // 13, hands % 13], dim=-1)
            add("legacy torch (21 subsets)", lambda ev=legacy, x=sr: ev.evaluate_hands_batch(x[:, :2], x[:, 2:]),
                n, n, reps=1 if device.type == "cpu" else 3)
        add("eval7 torch", lambda h=hands: eval7.evaluate(h), n, n)
        if device.type == "cuda":
            from pokerjev.hands import eval7_triton

            add("eval7 triton", lambda h=hands: eval7_triton.evaluate(h, block=256), n, n)  # int64 cards
            small = hands.to(torch.uint8)
            add("eval7 triton, uint8", lambda h=small: eval7_triton.evaluate(h, block=256), n, n)
    return rows


def random_policy_rollout(engine: BatchedHoldem, decks, gen):
    engine.reset(decks, dealer=torch.arange(engine.n, device=engine.device) % 2)
    amounts = torch.tensor(AMOUNTS, device=engine.device)
    while not bool(engine.done.all()):
        legal = engine.legal().float()
        legal[engine.done] = torch.tensor([0.0, 1.0, 0.0], device=engine.device)  # finished hands: ignored
        action = torch.multinomial(legal, 1, generator=gen).squeeze(1)
        amount = amounts[torch.randint(len(AMOUNTS), (engine.n,), device=engine.device, generator=gen)]
        engine.step(action, amount)
    return engine.profits()


def bench_engines(device, sizes):
    rows = []
    # PokerGame: the Python engine, one hand at a time.
    rng = random.Random(0)
    game = PokerGame(num_players=2, device="cpu")
    n_py = 2000
    t = time.perf_counter()
    for k in range(n_py):
        game.start_new_hand(dealer=k % 2, deck=Deck(random.Random(k)))
        while not game.is_hand_complete():
            legal = game.get_legal_actions(game.current_player)
            game.step(rng.choice(legal), rng.choice(AMOUNTS))
        game.determine_winner()
    s = time.perf_counter() - t
    rows.append({"engine": "PokerGame (python)", "batch": 1, "hands": n_py, "seconds": s, "hands_per_s": n_py / s})
    print(f"  {'PokerGame (python)':22s} {'':>16s}: {n_py / s:12,.0f} hands/s", flush=True)

    for n in sizes:
        gen = torch.Generator(device=device).manual_seed(0)
        decks = torch.rand(n, 52, generator=gen, device=device).argsort(dim=1)
        engine = BatchedHoldem(n, device=device)
        s = timed(lambda e=engine, d=decks, g=gen: random_policy_rollout(e, d, g), device, reps=3)
        rows.append({"engine": "BatchedHoldem", "batch": n, "hands": n, "seconds": s, "hands_per_s": n / s})
        print(f"  {'BatchedHoldem':22s} batch {n:>10,}: {n / s:12,.0f} hands/s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out")
    ap.add_argument("--evaluators-only", action="store_true", help="skip the engine benchmarks")
    args = ap.parse_args()
    device = torch.device(args.device)
    big = device.type == "cuda"
    eval_sizes = [256, 4096, 65_536, 1 << 20] + ([1 << 23] if big else [])
    engine_sizes = [1024, 16_384, 262_144] + ([1 << 20, 1 << 22] if big else [])

    print(f"evaluators on {device}")
    ev = bench_evaluators(device, eval_sizes)
    en = []
    if not args.evaluators_only:
        print(f"engines on {device}")
        en = bench_engines(device, engine_sizes)
    env = {
        "device": torch.cuda.get_device_name(device) if big else platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "threads": torch.get_num_threads(),
    }
    if big:
        import triton

        env["triton"] = triton.__version__
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"environment": env, "evaluators": ev, "engines": en}, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
