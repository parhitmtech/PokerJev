"""Phase 4c: what the river decision model costs to run, and what the solver gives on the same time budget.

    python scripts/bench_decide.py --mode gpu    --adapter runs/phase4/river_norm_ent0.3/adapter --spots runs/phase4/river_spots
    python scripts/bench_decide.py --mode gpu4bit ...   (needs bitsandbytes)
    python scripts/bench_decide.py --mode cpu    ...
    python scripts/bench_decide.py --mode solver --spots runs/phase4/river_spots

Modes:

- ``gpu``: Qwen3-8B + the adapter in bfloat16. ``decide()`` latency end to end (one decision per call: tokenizing,
  the whole prompt, reading the options), throughput when a board's decisions are batched behind one shared prefix,
  peak GPU memory, and EV loss on all test spots. Then the same with the adapter merged into the weights.
- ``gpu4bit``: the same with the base model quantized to 4-bit NF4 (bitsandbytes), for GPUs with less memory.
- ``cpu``: bfloat16 on the CPU only: latency on a sample of decisions, throughput and EV loss on a few boards, peak RAM.
- ``solver``: CFR+ on the test boards, stopped after k iterations, scored on the same spots (with both its average
  and its current strategy), and the time per iteration for one board on this machine's GPU and CPU. A real-time
  player that solves each board itself gets as many iterations as fit in its time budget; this says how good that is.

Writes a JSON file (``--out``) and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from pokerjev.llm.player import LLMPlayer, RiverState
from pokerjev.llm.river_data import WIDTH, load
from pokerjev.llm.river_text import _paths, hand_label, prefix_text

ITERATIONS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 1000)


def score(logps, examples):
    """Mean EV loss (pots) over all spots and the on-path ones; as in train_llm_river.py."""
    losses, on = [], []
    for logp, ex in zip(logps, examples):
        p = logp.exp().cpu().float().nan_to_num(0.0)
        best = ex.values.masked_fill(~ex.legal, float("-inf")).amax(-1)
        loss = best - (p * ex.values).sum(-1)
        losses.append(loss)
        on.append(loss[ex.on_path])
    return {"ev_loss": float(torch.cat(losses).mean()), "ev_loss_on_path": float(torch.cat(on).mean()),
            "spots": int(torch.cat(losses).numel())}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def state_of(ex, i) -> RiverState:
    pot, stack, node, hand = ex.queries[i]
    return RiverState(ex.board, hand_label(hand), pot, stack, [text for _, text in _paths(pot, stack)[node]])


def percentiles(xs):
    xs = sorted(xs)
    at = lambda q: xs[min(len(xs) - 1, int(q * len(xs)))]  # noqa: E731
    return {"p50_ms": 1e3 * at(0.5), "p90_ms": 1e3 * at(0.9), "p99_ms": 1e3 * at(0.99),
            "mean_ms": 1e3 * statistics.fmean(xs), "calls": len(xs)}


def load_player(args, device, quantize=False):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pokerjev.llm.policy import ChatCodec

    kw = {"dtype": torch.bfloat16, "use_kernels": False}
    if quantize:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = {"": 0}
    start = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    if not quantize:
        base = base.to(device)
    model = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    temperature = json.loads((args.adapter / "temperature.json").read_text())["temperature"]
    player = LLMPlayer(model, ChatCodec(AutoTokenizer.from_pretrained(args.model)), temperature)
    return player, time.perf_counter() - start


def timed(player, state, device):
    sync(device)
    t = time.perf_counter()
    player.probabilities(state)
    sync(device)
    return time.perf_counter() - t


@torch.no_grad()
def measure_model(player, examples, device, latency_calls, eval_boards, rng, reuse=False):
    """decide() latency on random test decisions (each on a random board; with ``reuse``, also a second decision on
    the same board), then batched throughput and EV loss over ``eval_boards`` boards."""
    llm = player._river_llm()
    llm.reuse_prefix, llm._kv = reuse, None
    picks = [(ex, rng.randrange(len(ex.queries))) for ex in rng.choices(examples, k=latency_calls + 3)]
    times, again = [], []
    for k, (ex, i) in enumerate(picks):
        t = timed(player, state_of(ex, i), device)
        if k >= 3:  # the first calls warm up
            times.append(t)
            if reuse:
                again.append(timed(player, state_of(ex, rng.randrange(len(ex.queries))), device))
    boards = examples[:eval_boards] if eval_boards else examples
    logps = []
    sync(device)
    t = time.perf_counter()
    for ex in boards:
        logps.append(llm.log_policy(player.codec.prefix_ids(prefix_text(ex.board, ex.pot, ex.stack)), ex.queries))
    sync(device)
    seconds = time.perf_counter() - t
    out = {"reuse_prefix": reuse, "decide_latency": percentiles(times), **score(logps, boards)}
    if again:
        out["decide_latency_same_board"] = percentiles(again)
    out["batched"] = {"decisions": out["spots"], "boards": len(boards), "seconds": seconds,
                      "decisions_per_s": out["spots"] / seconds, "ms_per_decision": 1e3 * seconds / out["spots"]}
    return out


def gpu_memory():
    return {"peak_gb": torch.cuda.max_memory_allocated() / 2**30, "device": torch.cuda.get_device_name()}


def run_model(args, mode):
    device = torch.device("cpu" if mode == "cpu" else "cuda")
    if mode == "cpu":
        torch.set_num_threads(args.threads or torch.get_num_threads())
    examples = load(args.spots / "test.jsonl")
    player, load_s = load_player(args, device, quantize=mode == "gpu4bit")
    calls = args.latency_calls or (20 if mode == "cpu" else 200)
    boards = args.eval_boards if args.eval_boards is not None else (2 if mode == "cpu" else 0)
    result = {"mode": mode, "load_seconds": load_s, "threads": torch.get_num_threads() if mode == "cpu" else None}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    def run(name, reuse):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result[name] = measure_model(player, examples, device, calls, boards, random.Random(0), reuse)
        if device.type == "cuda":
            result[name]["memory"] = gpu_memory()
        else:
            import resource  # Linux and macOS

            result[name]["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20

    # The adapter as trained, recomputing every prompt; then as LLMPlayer.from_pretrained runs it: merged (not for
    # 4-bit weights) and reusing the prompt's shared start
    if mode == "gpu":
        run("adapter", False)
    if mode != "gpu4bit":
        player.model = player.model.merge_and_unload()
        player._river = None
        if mode == "gpu":
            run("merged", False)
    run("default", True)
    return result


@torch.no_grad()
def run_solver(args):
    from pokerjev.solvers.cfr import CFRPlus
    from pokerjev.solvers.river_batch import ALL_HANDS, RiverBatch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    examples = load(args.spots / "test.jsonl")
    index = {pair: i for i, pair in enumerate(ALL_HANDS)}
    groups = {}
    for ex in examples:
        groups.setdefault((ex.pot, ex.stack), []).append(ex)
    per_k = {k: {"average": [], "current": []} for k in ITERATIONS}
    for (pot, stack), exs in groups.items():
        game = RiverBatch([ex.board for ex in exs], pot, stack, device=device, dtype=torch.float32)
        solver = CFRPlus(game)
        for k in ITERATIONS:
            solver.iterate(k - solver.t)
            for kind, strategy in (("average", solver.average()),
                                   ("current", [solver.current(n) for n in game.decision_nodes])):
                for b, ex in enumerate(exs):
                    p = torch.zeros(len(ex.queries), WIDTH)
                    for i, (_, _, node, hand) in enumerate(ex.queries):
                        row = strategy[node][b, index[tuple(hand)]].float().cpu()
                        p[i, : row.numel()] = row
                    per_k[k][kind].append((torch.log(p.clamp_min(1e-30)).masked_fill(~ex.legal, float("-inf")), ex))
        print(f"pot {pot} stack {stack}: {len(exs)} boards solved", flush=True)
    sweep = []
    for k in ITERATIONS:
        row = {"iterations": k}
        for kind in ("average", "current"):
            logps, exs = zip(*per_k[k][kind])
            row[kind] = score(logps, exs)
        sweep.append(row)

    def ms_per_iteration(dev, repeats):
        ex = examples[0]
        game = RiverBatch([ex.board], ex.pot, ex.stack, device=dev, dtype=torch.float32)
        solver = CFRPlus(game)
        solver.iterate(2)
        sync(torch.device(dev))
        t = time.perf_counter()
        solver.iterate(repeats)
        sync(torch.device(dev))
        return 1e3 * (time.perf_counter() - t) / repeats

    timing = {"cpu_threads": torch.get_num_threads(), "cpu_ms_per_iteration": ms_per_iteration("cpu", 10)}
    if device.type == "cuda":
        timing["gpu_ms_per_iteration"] = ms_per_iteration("cuda", 50)
        timing["device"] = torch.cuda.get_device_name()
    return {"mode": "solver", "boards": len(examples), "timing_one_board": timing, "sweep": sweep}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=["gpu", "gpu4bit", "cpu", "solver"], required=True)
    ap.add_argument("--spots", type=Path, required=True)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--latency-calls", type=int, help="decide() calls timed (default 200; 20 on the CPU)")
    ap.add_argument("--eval-boards", type=int, help="boards for throughput and EV loss (default all; 2 on the CPU)")
    ap.add_argument("--threads", type=int, help="CPU threads (cpu mode)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.mode != "solver" and not args.adapter:
        ap.error("--adapter is needed for the model modes")
    result = run_solver(args) if args.mode == "solver" else run_model(args, args.mode)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
