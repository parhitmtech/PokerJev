"""The fixed evaluation every Phase 3 method is scored on, so training runs and comparisons cannot drift apart.

The opponents are the named archetypes plus 64 styles sampled from the training distribution with a fixed seed. The
history lengths run from 0 to 100 hands. ``summarize`` reduces a raw ``train.evaluate_policies`` result to held-out
means (captured is total gained over total available) and per-archetype rows.
"""

from __future__ import annotations

import torch

from pokerjev.opponents import population as pop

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
