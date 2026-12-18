"""Compact masked PPO (no Stable-Baselines3): GAE, clipped objective, minibatch update."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.models.masked import masked_entropy, masked_log_probs


def compute_gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, last_values: np.ndarray,
                gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Generalised advantage estimation for arrays shaped [T, n_envs].

    ``dones[t]`` = 1 if the episode ended with transition t (no bootstrapping across it);
    ``last_values`` = V(s_T), used to bootstrap episodes cut by the end of the rollout.
    Returns (advantages, returns = advantages + values).
    """
    adv = np.zeros_like(rewards, dtype=np.float64)
    running = np.zeros(rewards.shape[1], dtype=np.float64)
    next_value = np.asarray(last_values, dtype=np.float64)
    for t in range(rewards.shape[0] - 1, -1, -1):
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * alive - values[t]
        running = delta + gamma * lam * alive * running
        adv[t] = running
        next_value = values[t]
    return adv.astype(np.float32), (adv + values).astype(np.float32)


def ppo_loss(new_logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, values: torch.Tensor,
             returns: torch.Tensor, entropy: torch.Tensor, clip_eps: float, vf_coef: float,
             ent_coef: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """loss = -E[min(r A, clip(r, 1-e, 1+e) A)] + vf_coef * 0.5 E[(V-R)^2] - ent_coef * E[H]."""
    ratio = torch.exp(new_logp - old_logp)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
    value_loss = 0.5 * (values - returns).pow(2).mean()
    ent = entropy.mean()
    total = policy_loss + vf_coef * value_loss - ent_coef * ent
    parts = {
        "policy_loss": policy_loss.detach(), "value_loss": value_loss.detach(), "entropy": ent.detach(),
        "clip_fraction": ((ratio - 1.0).abs() > clip_eps).float().mean().detach(),
    }
    return total, parts


def ppo_update(policy: nn.Module, optimizer: torch.optim.Optimizer, samples: list[dict],
               actions: np.ndarray, old_logp: np.ndarray, adv: np.ndarray, returns: np.ndarray,
               rl: dict, rng: np.random.Generator, device: torch.device) -> dict[str, float]:
    """``rl['epochs']`` shuffled passes over one rollout (all arrays are flat, length N)."""
    n = len(samples)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # normalised once per rollout
    tensors = [torch.as_tensor(a).to(device) for a in (actions, old_logp, adv, returns)]
    totals: dict[str, float] = {}
    count = 0
    for _ in range(rl["epochs"]):
        order = rng.permutation(n)
        for start in range(0, n, rl["minibatch_size"]):
            idx = order[start:start + rl["minibatch_size"]]
            batch = policy.collate([samples[i] for i in idx], device)
            logits, values = policy(batch)
            logp_all = masked_log_probs(logits, batch["mask"])
            a, olp, ad, ret = (t[torch.as_tensor(idx, device=device)] for t in tensors)
            new_logp = logp_all.gather(1, a[:, None]).squeeze(1)
            loss, parts = ppo_loss(new_logp, olp, ad, values, ret, masked_entropy(logp_all),
                                   rl["clip_eps"], rl["vf_coef"], rl["ent_coef"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), rl["max_grad_norm"])
            optimizer.step()
            for key, val in parts.items():
                totals[key] = totals.get(key, 0.0) + float(val)
            count += 1
    return {key: val / count for key, val in totals.items()}
