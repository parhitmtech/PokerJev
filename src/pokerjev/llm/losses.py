"""Policy-gradient losses for a one-word answer with exactly known action values.

* ``grpo``: Group Relative Policy Optimization as used for LLM post-training. For each decision, sample a group of
  ``G`` answers from the current policy, score each by its action's value, and push up the log-probability of each
  answer by its group-normalized advantage ``(r - mean r) / std r``. No value network; the group is the baseline.
  ``normalize_std=False`` keeps ``r - mean r`` (as in Dr. GRPO): dividing by the group's spread gives a decision
  where the actions differ by 0.001 chips the same push as one where they differ by 5.
* ``exact``: the expectation GRPO estimates, computed outright, since every action's value is known:
  ``-sum_a pi(a) (Q(a) - mean_legal Q)``. Same optimum (for each decision, the best action under the posterior),
  no sampling noise, but no per-decision scale normalization either.

Both take ``logp`` ``[Q, 3]`` (log-probabilities by action code, ``-inf`` where illegal) and ``values`` ``[Q, 3]``.
"""

from __future__ import annotations

import torch

ESTIMATORS = ("grpo", "exact")


def grpo_loss(logp: torch.Tensor, values: torch.Tensor, group: int, generator: torch.Generator | None = None,
              eps: float = 1e-4, normalize_std: bool = True) -> torch.Tensor:
    probs = logp.detach().exp().float().cpu()
    actions = torch.multinomial(probs, group, replacement=True, generator=generator).to(logp.device)  # [Q, G]
    rewards = values.to(logp.device).gather(1, actions)
    std = rewards.std(1, keepdim=True, unbiased=False)
    centred = rewards - rewards.mean(1, keepdim=True)
    advantage = torch.where(std > eps, centred / (std + eps), 0.0) if normalize_std else centred
    return -(advantage * logp.gather(1, actions)).mean()


def exact_loss(logp: torch.Tensor, values: torch.Tensor, legal: torch.Tensor, normalize: bool = False,
               eps: float = 1e-6) -> torch.Tensor:
    """``normalize`` divides each decision's advantages by their spread over the legal actions, so every decision
    pushes with the same size whatever is at stake, and an entropy bonus has one scale across games (the exact
    counterpart of GRPO's std normalization). Without it a decision worth a whole pot can make the policy certain
    in one step."""
    values, legal = values.to(logp.device), legal.to(logp.device)
    lf = legal.float()
    baseline = (values * lf).sum(-1, keepdim=True) / lf.sum(-1, keepdim=True)
    advantage = (values - baseline) * lf
    if normalize:
        std = ((advantage**2).sum(-1, keepdim=True) / lf.sum(-1, keepdim=True)).sqrt()
        advantage = advantage / (std + eps)
    return -(logp.exp() * advantage).sum(-1).mean()


def regret(logp: torch.Tensor, values: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Per decision: the best legal action's value minus the policy's expected value (chips; 0 is optimal)."""
    values, legal = values.to(logp.device), legal.to(logp.device)
    best = values.masked_fill(~legal, float("-inf")).amax(-1)
    return best - (logp.detach().exp() * values.masked_fill(~legal, 0.0)).sum(-1)


def entropy(logp: torch.Tensor, legal: torch.Tensor, differentiable: bool = False) -> torch.Tensor:
    """Per decision: the policy's entropy over the legal actions (nats). A fall to near zero early in training is
    the policy collapsing before it has learned which actions are good. ``differentiable`` keeps the gradient, for
    an entropy bonus."""
    legal = legal.to(logp.device)
    lp = (logp if differentiable else logp.detach()).masked_fill(~legal, 0.0)
    return -(lp.exp() * lp).masked_fill(~legal, 0.0).sum(-1)


def kl_to_reference(logp: torch.Tensor, ref_logp: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Mean ``KL(pi || reference)`` over decisions, both restricted to the legal actions."""
    legal = legal.to(logp.device)
    # Mask before subtracting: -inf - -inf at illegal actions is NaN, and torch.where would still pass its gradient.
    diff = logp.masked_fill(~legal, 0.0) - ref_logp.masked_fill(~legal, 0.0)
    return (logp.exp() * diff).sum(-1).mean()
