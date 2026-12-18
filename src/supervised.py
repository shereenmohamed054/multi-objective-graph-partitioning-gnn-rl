"""Supervised (non-RL) GNN baseline: behaviour cloning of a classical partitioner.

Teacher   : Kernighan-Lin, best cut of ``teacher_restarts`` random starts.
Labels    : partition ids have no meaning (swapping them gives the same partition), so they are
            relabelled by ORDER OF FIRST APPEARANCE in the env's node order: the first node is always 0,
            the first node from another block is 1, and so on. The label is then a function of the
            partial assignment the network sees, which removes the permutation ambiguity.
Training  : the model sees exactly the RL observation at each step (teacher forcing) and predicts the
            teacher's partition of the current node (masked cross-entropy).
Decoding  : identical to the RL agent (masked argmax in the env), hence capacity-feasible.

Known weakness to report: no DAgger, so at test time the model can reach states never seen in training.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.baselines import kernighan_lin
from src.graph_data import GraphData
from src.metrics import edge_cut_weight
from src.models.masked import masked_log_probs


def canonical_labels(assignment: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Relabel partitions by first appearance along ``order``."""
    mapping: dict[int, int] = {}
    for v in order:
        mapping.setdefault(int(assignment[v]), len(mapping))
    return np.array([mapping[int(a)] for a in assignment], dtype=np.int64)


def teacher_partition(gd: GraphData, k: int, epsilon: float, seed: int, restarts: int) -> np.ndarray:
    candidates = [kernighan_lin(gd, k, epsilon, seed + i) for i in range(restarts)]
    return min(candidates, key=lambda a: edge_cut_weight(gd, a))


def bc_update(policy: nn.Module, optimizer: torch.optim.Optimizer, samples: list[dict],
              labels: np.ndarray, valid: np.ndarray, rl: dict, rng: np.random.Generator,
              device: torch.device) -> dict[str, float]:
    """Same number of epochs / minibatches per rollout as PPO (equal gradient-step budget).

    ``valid[i] = 0`` drops samples whose teacher label was infeasible (only possible with
    non-unit node weights).
    """
    n = len(samples)
    lab = torch.as_tensor(labels).to(device)
    ok = torch.as_tensor(valid).to(device)
    loss_sum = acc_sum = 0.0
    count = 0
    for _ in range(rl["epochs"]):
        order = rng.permutation(n)
        for start in range(0, n, rl["minibatch_size"]):
            idx = order[start:start + rl["minibatch_size"]]
            batch = policy.collate([samples[i] for i in idx], device)
            logits, _ = policy(batch)
            t = torch.as_tensor(idx, device=device)
            target, weight = lab[t], ok[t]
            # an infeasible label would give -inf; point it at an allowed action (its weight is 0)
            safe = torch.where(weight > 0, target, batch["mask"].int().argmax(dim=1))
            logp = masked_log_probs(logits, batch["mask"]).gather(1, safe[:, None]).squeeze(1)
            loss = -(logp * weight).sum() / weight.sum().clamp(min=1.0)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), rl["max_grad_norm"])
            optimizer.step()
            pred = logits.masked_fill(~batch["mask"], float("-inf")).argmax(dim=1)
            loss_sum += float(loss.detach())
            acc_sum += float(((pred == target).float() * weight).sum() / weight.sum().clamp(min=1.0))
            count += 1
    return {"bc_loss": loss_sum / count, "bc_accuracy": acc_sum / count}
