"""Phase 4c: publish the river adapter and the river spots to the Hugging Face Hub.

    huggingface-cli login            # once, with a token that can write
    python scripts/publish_hf.py --adapter runs/phase4/river_norm_ent0.3/adapter --spots runs/phase4/river_spots \
        --dry-run                    # stage everything and show what would go up; nothing is uploaded

Without ``--dry-run`` it creates the two repos under your account (or ``--namespace``) and uploads them. They are
**private** unless ``--public`` is given, so they can be checked on the Hub first; making them public later is one
click in each repo's settings.

What goes up:

- **The model repo:** the LoRA adapter (adapter_config.json, adapter_model.safetensors), temperature.json (which
  ``LLMPlayer.from_pretrained`` reads), and the card from release/river_model_card.md.
- **The dataset repo:** data/train.jsonl and data/test.jsonl, each spot with readable fields added (the hand, the
  betting so far, the options and the full prompt; see release/river_dataset_card.md), summary.json and the card.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "temperature.json")


def readable(spot: dict) -> dict:
    """A spot with the fields a reader needs, from the same functions that wrote the training prompts."""
    from pokerjev.llm.river_text import _paths, hand_label, options, prefix_text, query_text, tree

    pot, stack, node, hand = spot["pot"], spot["stack"], spot["node"], tuple(spot["hand"])
    player = tree(pot, stack).decision_nodes[node].player
    return {
        "board": spot["board"], "pot": pot, "stack": stack,
        "hand_text": hand_label(hand),
        "player": "big blind" if player == 0 else "dealer",
        "river_actions": [text for _, text in _paths(pot, stack)[node]],
        "options": [text for _, text in options(pot, stack, node)],
        "values": spot["values"], "equilibrium": spot["equilibrium"], "on_path": spot["on_path"],
        "prompt": prefix_text(spot["board"], pot, stack) + query_text(pot, stack, node, hand),
        "node": node, "hand": list(hand),
    }


def stage_model(adapter: Path, out: Path, names: dict) -> None:
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("base_model_name_or_path") != "Qwen/Qwen3-8B":
        raise SystemExit(f"{adapter} was trained on {config.get('base_model_name_or_path')}, not Qwen/Qwen3-8B")
    out.mkdir(parents=True)
    for name in ADAPTER_FILES:
        if not (adapter / name).exists():
            raise SystemExit(f"{adapter} has no {name}")
        shutil.copy(adapter / name, out / name)
    card = (ROOT / "release" / "river_model_card.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(card.format_map(names), encoding="utf-8")


def stage_dataset(spots: Path, out: Path, names: dict) -> dict:
    (out / "data").mkdir(parents=True)
    counts = {}
    for split in ("train", "test"):
        boards, n = set(), 0
        with open(spots / f"{split}.jsonl") as src, open(out / "data" / f"{split}.jsonl", "w") as dst:
            for line in src:
                spot = json.loads(line)
                dst.write(json.dumps(readable(spot)) + "\n")
                boards.add((tuple(spot["board"]), spot["pot"], spot["stack"]))
                n += 1
        counts[f"{split}_spots"], counts[f"{split}_boards"] = n, len(boards)
    shutil.copy(spots / "summary.json", out / "summary.json")
    card = (ROOT / "release" / "river_dataset_card.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(card.format_map({**names, **counts}), encoding="utf-8")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--adapter", type=Path, required=True, help="the trained adapter folder")
    ap.add_argument("--spots", type=Path, required=True, help="the folder make_river_spots.py wrote")
    ap.add_argument("--namespace", help="Hub account or organization (default: the logged-in account)")
    ap.add_argument("--model-repo", default="pokerjev-qwen3-8b-river")
    ap.add_argument("--dataset-repo", default="pokerjev-river-spots")
    ap.add_argument("--stage", type=Path, default=Path("runs/phase4/release"), help="where to assemble the repos")
    ap.add_argument("--public", action="store_true", help="create the repos public (default: private)")
    ap.add_argument("--dry-run", action="store_true", help="stage only; upload nothing")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    namespace = args.namespace or (api.whoami()["name"] if not args.dry_run else "YOUR-ACCOUNT")
    names = {"namespace": namespace, "model_repo": args.model_repo, "dataset_repo": args.dataset_repo}
    if args.stage.exists():
        shutil.rmtree(args.stage)
    model_dir, data_dir = args.stage / "model", args.stage / "dataset"
    stage_model(args.adapter, model_dir, names)
    counts = stage_dataset(args.spots, data_dir, names)
    print(f"staged in {args.stage}: {counts}")
    for d in (model_dir, data_dir):
        for f in sorted(d.rglob("*")):
            if f.is_file():
                print(f"  {f.relative_to(args.stage)}  {f.stat().st_size / 1e6:.1f} MB")
    if args.dry_run:
        print("dry run: nothing uploaded. Read the two README.md files above, then run again without --dry-run.")
        return

    private = not args.public
    for kind, repo, folder in (("model", args.model_repo, model_dir), ("dataset", args.dataset_repo, data_dir)):
        repo_id = f"{namespace}/{repo}"
        api.create_repo(repo_id, repo_type=kind, private=private, exist_ok=True)
        api.upload_folder(repo_id=repo_id, repo_type=kind, folder_path=folder,
                          commit_message="PokerJev Phase 4c release")
        url = f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo_id}"
        print(f"{kind}: {url} ({'private' if private else 'public'})")


if __name__ == "__main__":
    main()
