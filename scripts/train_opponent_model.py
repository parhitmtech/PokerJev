"""Train the in-context opponent model on Leduc and evaluate it exactly.

    python scripts/train_opponent_model.py --device cuda --steps 20000 --safety 0.0 --out runs/opp_s0
    python scripts/train_opponent_model.py --device cpu --steps 200 --episodes 32 --hands 20 --out runs/smoke

Writes to ``--out``: ``config.json``, ``train_log.jsonl`` (loss and timing), ``eval_<step>.json`` (exact evaluation
during training), ``model.pt``, and ``final_eval.json``. The evaluation set is the named archetypes plus 64 styles
sampled from the training distribution with a fixed seed, so every run is scored on the same opponents.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from pokerjev.opponents import population as pop
from pokerjev.opponents.model import OpponentModel
from pokerjev.opponents.train import evaluate, loss_fn, make_batch

EVAL_LENGTHS = [0, 1, 2, 5, 10, 20, 50, 100]
ARCHETYPES = ["calling-station", "maniac", "nit", "over-bluffer", "random", "equilibrium"]


def evaluation_styles(sampled: int = 64) -> torch.Tensor:
    held_out = pop.sample_styles(sampled, torch.Generator().manual_seed(12345))
    return torch.cat([pop.archetype_styles(ARCHETYPES), held_out])


def summarize(result, n_arch):
    """Mean over the held-out sampled styles, and per archetype, at each history length."""
    out = {"lengths": result["lengths"], "held_out": {}, "archetypes": {}}

    def mean(row):
        return sum(row[n_arch:]) / len(row[n_arch:])

    for key in ("value", "exploitability"):
        out["held_out"][key] = [mean(row) for row in result[key]]
    for key in ("equilibrium_value", "best_response_value"):
        out["held_out"][key] = mean(result[key])
    # Captured over the held-out set: total gained over the equilibrium / total available. Averaging per-opponent
    # fractions instead would let opponents near the equilibrium (tiny gaps) dominate.
    eq, br = out["held_out"]["equilibrium_value"], out["held_out"]["best_response_value"]
    out["held_out"]["captured"] = [(v - eq) / (br - eq) for v in out["held_out"]["value"]]
    for i, name in enumerate(ARCHETYPES):
        out["archetypes"][name] = {
            "equilibrium_value": result["equilibrium_value"][i],
            "best_response_value": result["best_response_value"][i],
            **{k: [row[i] for row in result[k]] for k in ("value", "captured", "exploitability")},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--episodes", type=int, default=512, help="opponents per batch")
    ap.add_argument("--hands", type=int, default=100, help="maximum history length")
    ap.add_argument("--queries", type=int, default=32, help="decisions per opponent per batch")
    ap.add_argument("--safety", type=float, default=0.0, help="weight of the equilibrium in the target")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--encoder-layers", type=int, default=4)
    ap.add_argument("--decoder-layers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    model = OpponentModel(d=args.d, encoder_layers=args.encoder_layers, decoder_layers=args.decoder_layers,
                          max_hands=args.hands).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warmup)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "parameters": sum(p.numel() for p in model.parameters()),
              "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "torch": torch.__version__}
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)

    styles = evaluation_styles()
    eval_lengths = [n for n in EVAL_LENGTHS if n <= args.hands]
    log = open(args.out / "train_log.jsonl", "w")
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        batch = make_batch(args.episodes, args.hands, args.queries, device, gen, safety=args.safety)
        loss = loss_fn(model, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            rec = {"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0], "seconds": time.perf_counter() - start}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            summary = summarize(evaluate(model, styles, eval_lengths, device, repeats=4), len(ARCHETYPES))
            name = "final_eval.json" if step == args.steps else f"eval_{step}.json"
            (args.out / name).write_text(json.dumps({"step": step, **summary}, indent=2))
            h = summary["held_out"]
            print(f"eval @ {step}: held-out captured " + " ".join(f"n={n}:{c:+.3f}" for n, c in zip(eval_lengths, h["captured"])) +
                  f" | exploitability at n=max {h['exploitability'][-1]:.3f}", flush=True)
    torch.save({"config": config, "state_dict": model.state_dict()}, args.out / "model.pt")
    print(f"done in {time.perf_counter() - start:.0f} s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
