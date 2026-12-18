"""Inference: greedy (arg-max) decoding and the ``assign_fn`` wrapper used by ``src.evaluation``."""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch import nn

from src.graph_data import GraphData
from src.models import build_policy
from src.partition_env import PartitionEnv


@torch.no_grad()
def greedy_actions(policy: nn.Module, observations: list[dict], device: torch.device) -> np.ndarray:
    batch = policy.collate([policy.encode(o) for o in observations], device)
    logits, _ = policy(batch)
    return logits.masked_fill(~batch["mask"], float("-inf")).argmax(dim=1).cpu().numpy()


def decode_graphs(policy: nn.Module, graphs: list, env_kwargs: dict, device: torch.device,
                  seed: int = 0) -> list[dict]:
    """Decode many graphs in parallel (used for validation). Returns the env's episode dicts."""
    envs, obs = [], []
    for i, g in enumerate(graphs):
        env = PartitionEnv(graph=g, **env_kwargs)
        o, _ = env.reset(seed=seed + i)
        envs.append(env)
        obs.append(o)
    results: list[dict | None] = [None] * len(graphs)
    active = list(range(len(graphs)))
    while active:
        actions = greedy_actions(policy, [obs[i] for i in active], device)
        for i, a in zip(list(active), actions):
            obs[i], _, done, _, info = envs[i].step(int(a))
            if done:
                results[i] = info["episode"]
                active.remove(i)
    return results


def make_assign_fn(policy: nn.Module, cfg: dict, device: torch.device | str = "cpu", **env_overrides):
    """Wrap a trained policy as ``fn(gd, k, epsilon, seed) -> assignment`` (same as the baselines).

    ``env_overrides`` is for robustness tests, e.g. ``feature_noise_std=0.1``. The timed work is
    feature computation plus one forward pass per node.
    """
    device = torch.device(device)
    policy = policy.to(device).eval()
    env_kwargs = {**cfg["env"], **env_overrides}
    envs: dict[tuple, PartitionEnv] = {}

    def assign(gd: GraphData, k: int, epsilon: float, seed: int = 0) -> np.ndarray:
        if k != policy.k:
            raise ValueError(f"this policy was trained for k={policy.k}, not k={k}")
        env = envs.get((k, epsilon))
        if env is None:  # built once on a dummy graph so features are computed once per real graph
            env = envs[(k, epsilon)] = PartitionEnv(graph=nx.path_graph(2),
                                                    **{**env_kwargs, "k": k, "epsilon": epsilon})
        obs, _ = env.reset(seed=seed, options={"graph": gd})
        done = False
        while not done:
            obs, _, done, _, info = env.step(int(greedy_actions(policy, [obs], device)[0]))
        return info["episode"]["assignment"]

    return assign


def load_policy(path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Load a ``best.pt`` / ``final.pt`` checkpoint. Returns (policy in eval mode, checkpoint dict)."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    policy = build_policy(ckpt["arch"], ckpt["k"], ckpt["config"])
    policy.load_state_dict(ckpt["model"])
    return policy.to(device).eval(), ckpt
