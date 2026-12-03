---
license: apache-2.0
base_model: Qwen/Qwen3-8B
library_name: peft
pipeline_tag: text-generation
tags:
  - poker
  - texas-holdem
  - game-theory
  - reinforcement-learning
  - lora
datasets:
  - {namespace}/{dataset_repo}
---

# PokerJev: Qwen3-8B for hold'em river decisions

A LoRA adapter for [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), post-trained with reinforcement learning on
heads-up no-limit hold'em river decisions. Every training decision was graded exactly by a CFR+ solver: the reward
for each action is its expected value when both players play the equilibrium afterwards.

On 12,288 decisions from 384 boards it never saw, it gives up **0.058 pots per decision** against an equilibrium
opponent. The base model gives up 0.302 and equilibrium play 0.019, so the adapter closes **86%** of that gap. On the
decisions equilibrium play actually reaches, it gives up 0.036, against 0.061 for always checking or calling.

Part of [PokerJev](https://github.com/parhitmtech/PokerJev). The training method and every result are in its
[Phase 4 report](https://github.com/parhitmtech/PokerJev/blob/main/docs/PHASE4_REPORT.md).

## Use

The policy is read exactly. Each option is one letter, and the model's next-token probabilities over the legal letters
are its strategy; nothing is generated or parsed. PokerJev's `decide` builds the prompt the model was trained on and
reads it:

```python
# pip install "pokerjev[llm] @ git+https://github.com/parhitmtech/PokerJev"
from pokerjev.llm.player import LLMPlayer, RiverState

player = LLMPlayer.from_pretrained("{namespace}/{model_repo}")  # downloads Qwen3-8B and this adapter
state = RiverState(board="Ks 9d 5h 2c 2s", hand="Ac Kd", pot=100, stack=400, actions=["check", "bet 50"])
decision = player.decide(state)
print(decision.action, decision.probabilities)
```

`decide` samples from the model's probabilities, which is the strategy that was evaluated; `greedy=True` takes the
most likely action. It needs about 17 GB of GPU memory in bfloat16.

**The game it was trained on.** The river only: five board cards out, a pot both players put in equally, the stacks
behind. Bets and raises come from a menu (half the pot, the pot, all-in) with at most two per river. Training used
three pot and stack sizes: 100 with 400 behind, 200 with 300, and 60 with 470 chips. Other sizes work but were not
tested.

## Results

On the test spots ([dataset](https://huggingface.co/datasets/{namespace}/{dataset_repo}), boards disjoint from
training). EV loss is `max Q(a) − Σ π(a) Q(a)` in pots: what a policy gives up at a decision against an equilibrium
opponent. "On path" counts only the decisions equilibrium play reaches.

| Policy | EV loss | On path | Agreement with equilibrium |
|---|---:|---:|---:|
| Equilibrium (CFR+) | 0.019 | 0.0002 | 0.99 |
| **This adapter** | **0.058** | **0.036** | 0.80 |
| Always the first option | 0.147 | 0.113 | 0.74 |
| Uniform over the options | 0.220 | 0.115 | 0.43 |
| Always check or call | 0.257 | 0.061 | 0.68 |
| Qwen3-8B, no adapter | 0.302 | 0.121 | 0.36 |

## Training

- **Rewards:** for every legal action, its value from the solver (CFR+, 1,000 iterations per board, both players
  holding every hand), divided by the pot.
- **Objective:** the exact expected-value gradient `−Σ π(a)(Q(a) − mean Q)`, with every action's value known, so no
  sampling. Values are normalized per decision (divided by their spread over the legal actions), and there is an
  entropy bonus of 0.3. Without normalization, the policy collapsed to a fixed answer within 200 steps.
- **Data:** 600 steps of 8 boards x 16 decisions: 76,800 graded decisions from 3,072 training boards.
- **LoRA:** rank 16, alpha 32, on every linear layer (43.6M parameters). AdamW, learning rate 1e-4 with cosine decay,
  bfloat16, one A100 80GB for about an hour.

## Limitations

- Only river decisions, at the bet sizes of the menu. It does not play earlier streets.
- It is measured against an equilibrium opponent. Against a particular player, a strategy that exploits them would
  do better.
- About a third of the gap to equilibrium on the decisions equilibrium play reaches remains.

## License

Apache-2.0, like Qwen3-8B and PokerJev.
