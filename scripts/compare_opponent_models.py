"""Compare every Phase 3 method on identical histories, exactly.

    python scripts/compare_opponent_models.py --runs runs/phase3/safety_* --device cuda \\
        --out results/phase3/comparison.json

Methods:
* **transformer (safety s):** each trained checkpoint (``model.pt`` in a run directory);
* **Bayes:** exact posterior over 2,916 grid styles, then the best reply to the posterior mixture;
* **MAP:** the best response to the single most likely grid style;
* **equilibrium:** ignores the history entirely.

``--mix 0.25 0.5 0.75`` also scores each transformer and Bayes with the equilibrium mixed into its strategy,
``(1 - m) * strategy + m * equilibrium`` at every decision: the safety trade-off without retraining. (For the
imitation objective, that is the optimum of training with safety weight ``m``.)

All are scored on the same opponents (``opponents/evaluation.py``) and the same histories (same device and seed).
Captured 1.0 is the oracle best response, which knows the opponent's strategy exactly.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import torch

from pokerjev.opponents.bayes import BayesOpponentModel, bayes_policy_fn
from pokerjev.opponents.evaluation import ARCHETYPES, EVAL_LENGTHS, evaluation_styles, summarize
from pokerjev.opponents.model import OpponentModel
from pokerjev.opponents.train import equilibrium_tables, evaluate_policies, model_profile


def load_model(path: Path, device) -> OpponentModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    c = ckpt["config"]
    model = OpponentModel(d=c["d"], encoder_layers=c["encoder_layers"], decoder_layers=c["decoder_layers"],
                          max_hands=c["hands"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def cached(policy_at):
    """Remember a method's strategy per history length, so its mixed variants reuse it (the histories are the same
    for every method)."""
    memo = {}

    def at(history, context, n):
        if n not in memo:
            memo[n] = policy_at(history, context, n)
        return memo[n]
    return at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="run directories (globs allowed) holding model.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--max-hands", type=int, default=max(EVAL_LENGTHS))
    ap.add_argument("--sampled", type=int, default=64, help="held-out styles sampled from the training box")
    ap.add_argument("--no-baselines", action="store_true", help="score only the transformers (the baselines' results "
                    "for the same histories are in results/phase3/comparison.json)")
    ap.add_argument("--mix", type=float, nargs="*", default=[],
                    help="also score each transformer and Bayes mixed with the equilibrium at these weights")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device(args.device)
    lengths = [n for n in EVAL_LENGTHS if n <= args.max_hands]
    styles = evaluation_styles(args.sampled)
    k = max(lengths)

    methods, mixed = {}, {}
    for pattern in args.runs:
        for run in sorted(glob.glob(pattern)):
            ckpt = Path(run) / "model.pt"
            if not ckpt.exists():
                print(f"skipping {run}: no model.pt")
                continue
            model = load_model(ckpt, device)
            cfg = json.loads((Path(run) / "config.json").read_text())
            label = f"{Path(run).name}, {cfg.get('objective', 'imitation')}, safety {cfg.get('safety', '?')}"
            if cfg.get("kl"):
                label += f", kl {cfg['kl']}"
            name = f"transformer ({label})"
            methods[name] = cached(
                lambda h, ctx, n, m=model: model_profile(m, ctx, torch.full((ctx.shape[0],), n, device=device)))
            mixed[name] = methods[name]
    if not args.no_baselines:
        methods["Bayes (posterior over 2,916 styles)"] = cached(bayes_policy_fn(BayesOpponentModel(device=device), k))
        mixed["Bayes"] = methods["Bayes (posterior over 2,916 styles)"]
        methods["MAP (best response to the most likely style)"] = bayes_policy_fn(
            BayesOpponentModel(device=device, use_map=True), k)
        methods["equilibrium"] = lambda h, ctx, n: [t.expand(ctx.shape[0], -1, -1) for t in equilibrium_tables(device)]

    eq = equilibrium_tables(device)
    for name, base in mixed.items():
        for m in args.mix:
            methods[f"{name}, mixed {m}"] = (
                lambda h, ctx, n, base=base, m=m: [(1 - m) * t + m * e for t, e in zip(base(h, ctx, n), eq)])

    results = {}
    for name, policy_at in methods.items():
        start = time.perf_counter()
        with torch.no_grad():
            raw = evaluate_policies(policy_at, styles, lengths, device, repeats=args.repeats)
        results[name] = summarize(raw, len(ARCHETYPES))
        h = results[name]["held_out"]
        print(f"{name:48s} captured " + " ".join(f"{n}:{c:+.3f}" for n, c in zip(lengths, h["captured"])) +
              f" | exploitability@{k} {h['exploitability'][-1]:.3f}  [{time.perf_counter() - start:.0f}s]", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    env = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "torch": torch.__version__}
    args.out.write_text(json.dumps({"environment": env, "lengths": lengths, "repeats": args.repeats,
                                    "methods": results}, indent=2) + "\n")
    print(f"wrote {args.out}")
    # Held-out results only (captured and exploitability per length), for a short paste when there are many methods.
    print("=== held-out results (captured, exploitability per length) ===")
    for name, summary in results.items():
        h = summary["held_out"]
        print(json.dumps({name: {"captured": [round(c, 4) for c in h["captured"]],
                                 "exploitability": [round(x, 4) for x in h["exploitability"]]}},
                         separators=(",", ":"), ensure_ascii=False))
    # The same results, one compact line per method, for copying out of a terminal whose scrollback is short.
    print("=== compact results (one line per method) ===")
    print(json.dumps({"environment": env, "lengths": lengths, "repeats": args.repeats}, separators=(",", ":")))
    for name, summary in results.items():
        print(json.dumps({name: summary}, separators=(",", ":")))


if __name__ == "__main__":
    main()
