"""Phase 4a: post-train a language model with LoRA to play Leduc against an unknown opponent, graded by the solver.

    python scripts/train_llm_leduc.py --model Qwen/Qwen3-8B --estimator grpo --out runs/phase4/grpo

Each step: sample opponents and histories (``llm.leduc_data``), ask the model for one word at a set of decisions per
history, and update it with GRPO (or the exact expected-value gradient) on the exact action values. The model is
evaluated exactly before training (the base model, zero-shot) and every ``--eval-every`` steps, on the same
opponents and histories as ``scripts/compare_opponent_models.py --sampled 32 --repeats 1 --max-hands 20``.
``--steps 0`` only evaluates.

Writes config.json, train_log.jsonl, eval_<step>.json, and the LoRA adapter (adapter/).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from pokerjev.llm.leduc_data import sample_examples
from pokerjev.llm.losses import ESTIMATORS, entropy, exact_loss, grpo_loss, kl_to_reference, regret
from pokerjev.llm.policy import ChatCodec, LeducLLM
from pokerjev.opponents import population as pop
from pokerjev.opponents.evaluation import ARCHETYPES, evaluation_styles, summarize
from pokerjev.opponents.train import evaluate_policies

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", type=Path, help="start from (or, with --steps 0, evaluate) a saved LoRA adapter")
    ap.add_argument("--estimator", choices=ESTIMATORS, default="grpo")
    ap.add_argument("--group", type=int, default=8, help="GRPO: answers sampled per decision")
    ap.add_argument("--no-std", action="store_true", help="GRPO: do not divide advantages by the group's std")
    ap.add_argument("--kl", type=float, default=0.0, help="weight of KL(policy || base model)")
    ap.add_argument("--normalize", action="store_true",
                    help="exact estimator: divide each decision's advantages by their spread (scale-free updates)")
    ap.add_argument("--entropy-bonus", type=float, default=0.0,
                    help="subtract this times the policy's entropy (chips per nat), against early collapse")
    ap.add_argument("--temperature", type=float,
                    help="policy temperature; by default calibrated on the base model (see --target-entropy)")
    ap.add_argument("--target-entropy", type=float, default=0.5,
                    help="calibrate the temperature so the base model's entropy is this fraction of the maximum")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--episodes", type=int, default=8, help="opponents (histories) per step")
    ap.add_argument("--queries", type=int, default=16, help="decisions per history")
    ap.add_argument("--max-hands", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-sampled", type=int, default=32)
    ap.add_argument("--eval-lengths", type=int, nargs="+", default=[0, 5, 20])
    ap.add_argument("--chunk", type=int, default=96, help="queries per forward pass at evaluation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    # No Hub kernels: transformers would download them (failing offline, as on SOL compute nodes), and they need the
    # optional `kernels` package. The built-in PyTorch layers are used instead.
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device)
    if args.adapter:
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=args.steps > 0)
    else:
        model = get_peft_model(base, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                                target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    game = pop.game()
    llm = LeducLLM(model, ChatCodec(tokenizer), game, chunk=args.chunk)
    if args.temperature is None:
        saved = None
        if args.adapter and (args.adapter / "temperature.json").exists():
            saved = json.loads((args.adapter / "temperature.json").read_text())["temperature"]
        if saved is not None:
            llm.temperature = saved
        else:
            model.eval()
            calibration = sample_examples(16, args.max_hands, args.queries, torch.Generator().manual_seed(999))
            llm.calibrate_temperature(calibration, args.target_entropy)
            model.train()
    else:
        llm.temperature = args.temperature
    trainable = [p for p in model.parameters() if p.requires_grad]
    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "trainable_parameters": sum(p.numel() for p in trainable), "policy_temperature": llm.temperature,
              "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "torch": torch.__version__}
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)

    styles = evaluation_styles(args.eval_sampled)
    lengths = sorted(set(args.eval_lengths))

    def run_eval(step):
        model.eval()
        start = time.perf_counter()
        with torch.no_grad():
            raw = evaluate_policies(llm.policy_at(device), styles, lengths, device, repeats=1)
        summary = summarize(raw, len(ARCHETYPES))
        (args.out / f"eval_{step}.json").write_text(json.dumps({"step": step, **summary}, indent=2))
        h = summary["held_out"]
        print(f"eval @ {step}: held-out captured " + " ".join(f"n={n}:{c:+.3f}" for n, c in zip(lengths, h["captured"]))
              + " | exploitability " + " ".join(f"{x:.3f}" for x in h["exploitability"])
              + f"  [{time.perf_counter() - start:.0f}s]", flush=True)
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
        examples = sample_examples(args.episodes, args.max_hands, args.queries, gen)
        total, regrets, entropies, kls, tokens = 0.0, [], [], [], 0
        for ex in examples:
            prefix = llm.prefix_ids(ex.hands, ex.indices)
            tokens += len(prefix)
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
            (loss / len(examples)).backward()
            total += loss.item() / len(examples)
            regrets.append(regret(logp, ex.values, ex.legal).mean().item())
            entropies.append(entropy(logp, ex.legal).mean().item())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        rec = {"step": step, "loss": total, "regret": sum(regrets) / len(regrets),
               "entropy": sum(entropies) / len(entropies), "lr": sched.get_last_lr()[0],
               "prefix_tokens": tokens / len(examples), "seconds": time.perf_counter() - start}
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
