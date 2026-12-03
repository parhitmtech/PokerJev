"""Phase 4b: post-train a language model with LoRA on hold'em river decisions, graded by the solver.

    python scripts/make_river_spots.py --device cuda --out runs/phase4/river_spots     # once
    python scripts/train_llm_river.py --spots runs/phase4/river_spots --out runs/phase4/river_grpo

Each step draws boards from the training spots, asks the model for a letter at each of their spots, and updates it
on the exact action values (GRPO or the exact expected-value gradient, as on Leduc). Evaluation, before training and
every ``--eval-every`` steps, is on the test spots (boards never seen in training):

* *EV loss*: the best action's value minus the policy's expected value, in pots, averaged over spots; on all test
  spots and on those equilibrium play reaches;
* *agreement*: the probability the policy puts on actions the equilibrium plays (more than 5% of the time).

The equilibrium itself, uniform random play and always check/call are scored on the same spots for reference.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from pokerjev.llm.losses import ESTIMATORS, entropy, exact_loss, grpo_loss, kl_to_reference
from pokerjev.llm.policy import ChatCodec, RiverLLM
from pokerjev.llm.river_data import load, sample
from pokerjev.llm.river_text import tree
from pokerjev.solvers.limit_games import CALL

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def score(logp_by_example, examples):
    """Mean EV loss (pots) over all spots and over on-path spots, and agreement with the equilibrium."""
    losses, on, agree = [], [], []
    for logp, ex in zip(logp_by_example, examples):
        p = logp.exp().cpu().float()
        best = ex.values.masked_fill(~ex.legal, float("-inf")).amax(-1)
        loss = best - (p * ex.values).sum(-1)
        losses.append(loss)
        on.append(loss[ex.on_path])
        agree.append((p * (ex.equilibrium > 0.05)).sum(-1))
    cat = torch.cat
    return {"ev_loss": float(cat(losses).mean()), "ev_loss_on_path": float(cat(on).mean()),
            "agreement": float(cat(agree).mean()), "spots": int(cat(losses).numel())}


def reference_scores(examples):
    """The equilibrium, uniform random play and always check/call, on the same spots."""
    def table(fn):
        return [torch.log(fn(ex).clamp_min(1e-30)).masked_fill(~ex.legal, float("-inf")) for ex in examples]

    def uniform(ex):
        return ex.legal.float() / ex.legal.float().sum(-1, keepdim=True)

    def passive(ex):
        out = torch.zeros_like(ex.values)
        for i, (pot, stack, node, _) in enumerate(ex.queries):
            out[i, tree(pot, stack).decision_nodes[node].actions.index(CALL)] = 1.0
        return out

    def first(ex):  # always option A: a model stuck on one letter scores this
        out = torch.zeros_like(ex.values)
        out[:, 0] = 1.0
        return out

    return {"equilibrium": score(table(lambda ex: ex.equilibrium), examples), "uniform": score(table(uniform), examples),
            "check_call": score(table(passive), examples), "always_A": score(table(first), examples)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spots", type=Path, required=True, help="directory with train.jsonl and test.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--estimator", choices=ESTIMATORS, default="grpo")
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--no-std", action="store_true")
    ap.add_argument("--kl", type=float, default=0.0)
    ap.add_argument("--normalize", action="store_true",
                    help="exact estimator: divide each decision's advantages by their spread (scale-free updates)")
    ap.add_argument("--entropy-bonus", type=float, default=0.0)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--target-entropy", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--boards", type=int, default=8, help="boards per step")
    ap.add_argument("--queries", type=int, default=16, help="spots per board")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-boards", type=int, default=0, help="test boards to score (0: all)")
    ap.add_argument("--chunk", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    train, test = load(args.spots / "train.jsonl"), load(args.spots / "test.jsonl")
    if args.eval_boards:
        test = random.Random(1).sample(test, min(args.eval_boards, len(test)))
    refs = reference_scores(test)
    print("reference on the test spots:", json.dumps(refs), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device)
    if args.adapter:
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=args.steps > 0)
    else:
        model = get_peft_model(base, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                                target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    llm = RiverLLM(model, ChatCodec(tokenizer), chunk=args.chunk)
    if args.temperature is not None:
        llm.temperature = args.temperature
    elif args.adapter and (args.adapter / "temperature.json").exists():
        llm.temperature = json.loads((args.adapter / "temperature.json").read_text())["temperature"]
    else:
        model.eval()
        llm.calibrate_temperature(sample(train, 16, args.queries, random.Random(999)), args.target_entropy)
    trainable = [p for p in model.parameters() if p.requires_grad]
    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "trainable_parameters": sum(p.numel() for p in trainable), "policy_temperature": llm.temperature,
              "train_boards": len(train), "test_boards": len(test), "reference": refs,
              "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "torch": torch.__version__}
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)

    def run_eval(step):
        model.eval()
        start = time.perf_counter()
        with torch.no_grad():
            logps = [llm.log_policy(llm.prefix_for(ex), ex.queries) for ex in test]
        s = score(logps, test)
        (args.out / f"eval_{step}.json").write_text(json.dumps({"step": step, **s}, indent=2))
        print(f"eval @ {step}: EV loss {s['ev_loss']:.4f} pots (on path {s['ev_loss_on_path']:.4f}) | agreement "
              f"{s['agreement']:.3f} | {s['spots']} spots  [{time.perf_counter() - start:.0f}s]", flush=True)
        model.train()

    run_eval(0)
    if args.steps == 0:
        return
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    warmup = max(1, min(30, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    log = open(args.out / "train_log.jsonl", "w")
    start = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        batch = sample(train, args.boards, args.queries, rng)
        total, losses, entropies, kls = 0.0, [], [], []
        for ex in batch:
            prefix = llm.prefix_for(ex)
            logp = llm.log_policy(prefix, ex.queries)
            if args.estimator == "grpo":
                loss = grpo_loss(logp, ex.values, args.group, gen, normalize_std=not args.no_std)
            else:
                loss = exact_loss(logp, ex.values, ex.legal, normalize=args.normalize)
            if args.entropy_bonus:
                loss = loss - args.entropy_bonus * entropy(logp, ex.legal, differentiable=True).mean()
            if args.kl:
                with torch.no_grad(), model.disable_adapter():
                    ref = llm.log_policy(prefix, ex.queries)
                kl = kl_to_reference(logp, ref, ex.legal)
                loss = loss + args.kl * kl
                kls.append(kl.item())
            (loss / len(batch)).backward()
            total += loss.item() / len(batch)
            values, legal = ex.values.to(logp.device), ex.legal.to(logp.device)
            best = values.masked_fill(~legal, float("-inf")).amax(-1)
            losses.append((best - (logp.detach().exp() * values).sum(-1)).mean().item())
            entropies.append(entropy(logp, ex.legal).mean().item())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        rec = {"step": step, "loss": total, "ev_loss": sum(losses) / len(losses),
               "entropy": sum(entropies) / len(entropies), "lr": sched.get_last_lr()[0],
               "seconds": time.perf_counter() - start}
        if kls:
            rec["kl"] = sum(kls) / len(kls)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 10 == 0 or step == 1:
            print(rec, flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            model.save_pretrained(args.out / "adapter")
            (args.out / "adapter" / "temperature.json").write_text(json.dumps({"temperature": llm.temperature}))
            run_eval(step)
    print(f"done in {time.perf_counter() - start:.0f} s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
