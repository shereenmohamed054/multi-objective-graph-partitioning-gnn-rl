"""Gymnasium environment for sequential k-way graph partitioning.

MDP summary (synthetic simulator; deterministic transitions)
------------------------------------------------------------
* Episode : one graph. The agent places the nodes one by one in a FIXED order
            (``node_order``: bfs | degree | index). Episode ends when all n nodes are placed.
* Action  : Discrete(k) = partition id for the *current* node (``obs['current_node']``).
            Choosing WHICH node comes next is not part of the action space (documented
            simplification; a policy-chosen order is future work). Hence "mask already-assigned
            nodes" is satisfied by construction.
* Mask    : ``obs['action_mask']`` (also ``env.action_masks()``) allows partition p only if
            load_p + w_v <= capacity = ceil((1+eps) W/k). If NO partition fits (possible only with
            non-unit node weights) the least-loaded partition is allowed and the violation is logged.
            Masking is applied by the POLICY. If an agent ignores the mask, the env still executes
            the action, counts it (``invalid_actions``, ``step_violations``) and, if
            ``violation_penalty > 0``, penalises it. This is what the "no masking" ablation uses.
* Reward  : per step  r = r_cut + r_bal + r_viol  (+ r_bonus at the end), with
              r_cut  = -w_cut * delta_cut / total_edge_weight
              r_bal  = -w_bal * (Phi_after - Phi_before),  Phi = max(0, max_load / (W/k) - 1)
              r_viol = -violation_penalty * overflow_increase / (W/k)
              r_bonus= terminal_bonus if the episode had zero violations (default 0)
            Both terms telescope: sum_t r_cut = -w_cut * final cut ratio and
            sum_t r_bal = -w_bal * final imbalance, so with gamma = 1 the return equals the
            weighted objective being reported. Each component is logged separately in ``info``.
* Obs     : dict (see ``_obs``). Graph size changes between episodes, so the observation space is
            rebuilt on every ``reset`` (documented; fixed-graph envs have a fixed space).
"""
from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces

from src.features import static_node_features
from src.graph_data import NODE_ORDERS, GraphData, GraphLike, as_graph_data, compute_node_order
from src.metrics import capacity as compute_capacity
from src.metrics import evaluate_partition, feasible_mask

GraphSamplerFn = Callable[[np.random.Generator], GraphLike]


class PartitionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        k: int = 2,
        epsilon: float = 0.1,
        w_cut: float = 1.0,
        w_bal: float = 1.0,
        violation_penalty: float = 0.0,
        terminal_bonus: float = 0.0,
        node_order: str = "bfs",
        partition_context: bool = True,
        feature_noise_std: float = 0.0,
        include_pagerank: bool = True,
        graph: GraphLike | None = None,
        graph_sampler: GraphSamplerFn | None = None,
    ):
        super().__init__()
        if k < 2:
            raise ValueError("k must be >= 2")
        if epsilon < 0:
            raise ValueError("epsilon must be >= 0")
        if node_order not in NODE_ORDERS:
            raise ValueError(f"node_order must be one of {NODE_ORDERS}")
        if graph is None and graph_sampler is None:
            raise ValueError("Provide either a fixed `graph` or a `graph_sampler`")
        self.k, self.epsilon = int(k), float(epsilon)
        self.w_cut, self.w_bal = float(w_cut), float(w_bal)
        self.violation_penalty, self.terminal_bonus = float(violation_penalty), float(terminal_bonus)
        self.node_order = node_order
        self.partition_context = bool(partition_context)
        self.feature_noise_std = float(feature_noise_std)
        self.include_pagerank = bool(include_pagerank)
        self._fixed = None if graph is None else as_graph_data(graph)
        self._sampler = graph_sampler
        self.action_space = spaces.Discrete(self.k)
        init_rng = np.random.default_rng(0)
        first = self._fixed if self._fixed is not None else as_graph_data(graph_sampler(init_rng))
        self._load_instance(first, init_rng)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, cfg: dict, split: str = "train", graph: GraphLike | None = None, **overrides):
        """Build an env from a loaded YAML config (``cfg['env']`` + ``cfg['graphs']``)."""
        from src.generators import GraphSampler  # local import avoids a cycle at import time

        kwargs = dict(cfg["env"])
        kwargs.update(overrides)
        if graph is not None:
            return cls(graph=graph, **kwargs)
        g = cfg["graphs"]
        sampler = GraphSampler(split, g["train_families"], g["train_size_range"], gcfg=g)
        return cls(graph_sampler=sampler, **kwargs)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options and "graph" in options:
            gd = as_graph_data(options["graph"])
        elif self._fixed is not None:
            gd = self._fixed
        else:
            gd = as_graph_data(self._sampler(self.np_random))
        self._load_instance(gd, self.np_random)
        return self._obs(), {"n": gd.n, "m": gd.m, "capacity": self.capacity}

    def action_masks(self) -> np.ndarray:
        """int8 [k]; 1 = partition allowed for the current node (all zeros once finished)."""
        if self.done:
            return np.zeros(self.k, dtype=np.int8)
        w = self.gd.node_weight[self.order[self.t]]
        # shared rule (see metrics.feasible_mask), incl. the least-loaded deadlock fallback
        return feasible_mask(self.loads, w, self.capacity).astype(np.int8)

    def step(self, action: int):
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        a = int(action)
        if not 0 <= a < self.k:
            raise ValueError(f"action must be in [0, {self.k}), got {a}")
        gd, v = self.gd, int(self.order[self.t])
        w_v = gd.node_weight[v]
        mask_before = self.action_masks()
        ignored_mask = mask_before[a] == 0

        # --- transition (deterministic) ---------------------------------
        nb, nw = gd.nbrs[v], gd.nbr_w[v]
        nb_assign = self.assignment[nb]
        delta_cut = float(nw[(nb_assign >= 0) & (nb_assign != a)].sum())  # new cut edges created
        max_before = self.loads.max()
        load_before = self.loads[a]
        self.loads[a] += w_v
        overflow = max(0.0, self.loads[a] - self.capacity) - max(0.0, load_before - self.capacity)
        violated = overflow > 1e-9
        delta_imb = self._phi(self.loads.max()) - self._phi(max_before)
        self.assignment[v] = a
        self._onehot[v, :] = 0.0
        self._onehot[v, a] = 1.0
        self.cut += delta_cut
        self.t += 1
        self.step_violations += int(violated)
        self.invalid_actions += int(ignored_mask)

        # --- reward (each component logged separately) -------------------
        denom = gd.total_edge_weight if gd.total_edge_weight > 0 else 1.0
        r_cut = -self.w_cut * delta_cut / denom
        r_bal = -self.w_bal * delta_imb
        r_viol = -self.violation_penalty * overflow / self.ideal
        terminated = self.t == gd.n
        self.done = terminated
        r_bonus = self.terminal_bonus if (terminated and self.step_violations == 0) else 0.0
        reward = r_cut + r_bal + r_viol + r_bonus
        for key, val in (("cut", r_cut), ("bal", r_bal), ("viol", r_viol), ("bonus", r_bonus)):
            self._returns[key] += val

        info: dict[str, Any] = {
            "node": v, "partition": a, "delta_cut": delta_cut, "delta_imbalance": delta_imb,
            "r_cut": r_cut, "r_bal": r_bal, "r_viol": r_viol, "r_bonus": r_bonus,
            "violated": bool(violated), "ignored_mask": bool(ignored_mask),
            "step_violations": self.step_violations, "invalid_actions": self.invalid_actions,
        }
        if terminated:
            metrics = evaluate_partition(gd, self.assignment, self.k, self.epsilon)
            metrics.update(
                step_violations=self.step_violations, invalid_actions=self.invalid_actions,
                return_cut=self._returns["cut"], return_bal=self._returns["bal"],
                return_viol=self._returns["viol"], return_bonus=self._returns["bonus"],
                return_total=sum(self._returns.values()), assignment=self.assignment.copy(),
            )
            info["episode"] = metrics
        return self._obs(), float(reward), bool(terminated), False, info

    # ------------------------------------------------------------------ internals
    def _phi(self, max_load: float) -> float:
        """Imbalance potential: max_load / ideal - 1, floored at 0 (partial loads below ideal cost nothing)."""
        return max(0.0, float(max_load) / self.ideal - 1.0)

    def _load_instance(self, gd: GraphData, rng: np.random.Generator) -> None:
        if gd.n < 2:
            raise ValueError("Graph needs at least 2 nodes")
        self.gd = gd
        self.order = compute_node_order(gd, self.node_order)
        feats = static_node_features(gd, self.include_pagerank)
        if self.feature_noise_std > 0:  # robustness test: the agent sees noisy features, metrics stay exact
            feats = feats + rng.normal(0.0, self.feature_noise_std, feats.shape).astype(np.float32)
        self._node_feats = feats.astype(np.float32)
        self.ideal = gd.total_node_weight / self.k
        self.capacity = compute_capacity(gd.total_node_weight, self.k, self.epsilon)
        self._edge_index = gd.edge_index()
        self._edge_weight = gd.directed_edge_weight()
        self.assignment = np.full(gd.n, -1, dtype=np.int64)
        self.loads = np.zeros(self.k, dtype=np.float64)
        self.cut = 0.0
        self.t = 0
        self.done = False
        self.step_violations = 0
        self.invalid_actions = 0
        self._returns = {"cut": 0.0, "bal": 0.0, "viol": 0.0, "bonus": 0.0}
        self._onehot = np.zeros((gd.n, self.k + 1), dtype=np.float32)
        self._onehot[:, self.k] = 1.0  # last column = "unassigned" flag
        n, m2, f = gd.n, self._edge_index.shape[1], self._node_feats.shape[1]
        self.observation_space = spaces.Dict({
            "node_features": spaces.Box(-np.inf, np.inf, (n, f), np.float32),
            "assignment": spaces.Box(0.0, 1.0, (n, self.k + 1), np.float32),
            "edge_index": spaces.Box(0, max(n - 1, 1), (2, m2), np.int64),
            "edge_weight": spaces.Box(0.0, np.inf, (m2,), np.float32),
            "global_features": spaces.Box(-np.inf, np.inf, (self.k + 2,), np.float32),
            "current_node": spaces.Discrete(n),
            "action_mask": spaces.Box(0, 1, (self.k,), np.int8),
        })

    def _obs(self) -> dict[str, np.ndarray]:
        """Observation dict.
        node_features   [n, F]   static (possibly noisy) features
        assignment      [n, k+1] one-hot partition + unassigned flag (zeros if partition_context=False)
        edge_index      [2, 2m]  both directions;  edge_weight [2m]
        global_features [k+2]    load_p/capacity (k values), fraction assigned, cut/total edge weight
        current_node    int      node to be placed next (0 after the episode ends)
        action_mask     [k]      allowed partitions
        """
        denom = self.gd.total_edge_weight if self.gd.total_edge_weight > 0 else 1.0
        glob = np.concatenate([self.loads / self.capacity, [self.t / self.gd.n, self.cut / denom]]).astype(np.float32)
        assign = self._onehot.copy()
        if not self.partition_context:  # ablation: hide all partition-context information
            assign[:] = 0.0
            glob[:] = 0.0
        return {
            "node_features": self._node_feats.copy(),
            "assignment": assign,
            "edge_index": self._edge_index.copy(),
            "edge_weight": self._edge_weight.copy(),
            "global_features": glob,
            "current_node": np.int64(0 if self.done else self.order[self.t]),
            "action_mask": self.action_masks(),
        }
