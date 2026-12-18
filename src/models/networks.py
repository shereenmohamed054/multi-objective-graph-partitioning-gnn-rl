"""Actor-critic networks.

Every policy has the same three-method interface, so PPO, imitation learning and evaluation
do not care which architecture they are driving:

    sample = policy.encode(obs)              # env observation dict -> small tensor dict (CPU)
    batch  = policy.collate(samples, device) # list of samples -> one batch
    logits, value = policy(batch)            # [B, k], [B]

GNNPolicy : GraphSAGE (or GAT) over the whole graph. Node input = static features || assignment
            one-hot. Readout = embedding of the current node || mean of all node embeddings ||
            global features, followed by separate actor and critic MLP heads.
MLPPolicy : no learned graph encoder. Hand-crafted features of the current node (see mlp_features).

Note: SAGEConv / GATConv here do not use edge weights. The main experiments use unit weights; with
weighted graphs the weights enter only through the degree features (documented limitation).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATConv, SAGEConv, global_mean_pool


def _init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def _head(in_dim: int, hidden: Sequence[int], out_dim: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [_init(nn.Linear(in_dim, h), 2**0.5), nn.Tanh()]
        in_dim = h
    layers.append(_init(nn.Linear(in_dim, out_dim), out_gain))
    return nn.Sequential(*layers)


class GNNPolicy(nn.Module):
    def __init__(self, node_dim: int, k: int, hidden: int = 64, layers: int = 3,
                 head_hidden: Sequence[int] = (64,), conv: str = "sage", gat_heads: int = 4,
                 use_mask: bool = True):
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")
        self.k, self.use_mask = int(k), bool(use_mask)
        convs = []
        in_dim = node_dim + k + 1  # static features || one-hot assignment + "unassigned"
        for _ in range(layers):
            if conv == "sage":
                convs.append(SAGEConv(in_dim, hidden))
            elif conv == "gat":
                if hidden % gat_heads:
                    raise ValueError("hidden must be divisible by gat_heads")
                convs.append(GATConv(in_dim, hidden // gat_heads, heads=gat_heads))
            else:
                raise ValueError(f"unknown conv {conv!r}; use 'sage' or 'gat'")
            in_dim = hidden
        self.convs = nn.ModuleList(convs)
        readout = 2 * hidden + k + 2
        self.actor = _head(readout, head_hidden, k, 0.01)  # small gain: near-uniform start
        self.critic = _head(readout, head_hidden, 1, 1.0)

    def encode(self, obs: dict) -> dict[str, torch.Tensor]:
        x = np.concatenate([obs["node_features"], obs["assignment"]], axis=1)
        mask = obs["action_mask"].astype(bool) if self.use_mask else np.ones(self.k, dtype=bool)
        return {
            "x": torch.from_numpy(x),
            "edge_index": torch.from_numpy(obs["edge_index"]),
            "current": torch.tensor(int(obs["current_node"])),
            "glob": torch.from_numpy(obs["global_features"]),
            "mask": torch.from_numpy(mask.copy()),
        }

    def collate(self, samples: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
        """Disjoint union of the graphs (node ids are shifted by a per-graph offset)."""
        sizes = torch.tensor([s["x"].shape[0] for s in samples])
        offsets = torch.cumsum(sizes, 0) - sizes
        return {
            "x": torch.cat([s["x"] for s in samples]).to(device),
            "edge_index": torch.cat([s["edge_index"] + o for s, o in zip(samples, offsets)], dim=1).to(device),
            "batch": torch.repeat_interleave(torch.arange(len(samples)), sizes).to(device),
            "current": (torch.stack([s["current"] for s in samples]) + offsets).to(device),
            "glob": torch.stack([s["glob"] for s in samples]).to(device),
            "mask": torch.stack([s["mask"] for s in samples]).to(device),
        }

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        h = batch["x"]
        for conv in self.convs:
            h = torch.relu(conv(h, batch["edge_index"]))
        pooled = global_mean_pool(h, batch["batch"], size=batch["glob"].shape[0])
        z = torch.cat([h[batch["current"]], pooled, batch["glob"]], dim=1)
        return self.actor(z), self.critic(z).squeeze(-1)


def mlp_features(obs: dict) -> np.ndarray:
    """Hand-crafted input of the MLP baseline, built ONLY from the observation the GNN also gets:

      static features of the current node                                   [F]
      share of its edge weight going to each partition / to unplaced nodes  [k + 1]
      global features (loads, fraction assigned, cut so far)                [k + 2]
    """
    v = int(obs["current_node"])
    src, dst = obs["edge_index"]
    sel = src == v
    w = obs["edge_weight"][sel]
    total = float(w.sum())
    share = w @ obs["assignment"][dst[sel]] / (total if total > 0 else 1.0)
    return np.concatenate([obs["node_features"][v], share, obs["global_features"]]).astype(np.float32)


class MLPPolicy(nn.Module):
    def __init__(self, node_dim: int, k: int, hidden: Sequence[int] = (128, 128), use_mask: bool = True):
        super().__init__()
        self.k, self.use_mask = int(k), bool(use_mask)
        in_dim = node_dim + (k + 1) + (k + 2)
        self.actor = _head(in_dim, hidden, k, 0.01)
        self.critic = _head(in_dim, hidden, 1, 1.0)

    def encode(self, obs: dict) -> dict[str, torch.Tensor]:
        mask = obs["action_mask"].astype(bool) if self.use_mask else np.ones(self.k, dtype=bool)
        return {"feat": torch.from_numpy(mlp_features(obs)), "mask": torch.from_numpy(mask.copy())}

    def collate(self, samples: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
        return {key: torch.stack([s[key] for s in samples]).to(device) for key in ("feat", "mask")}

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(batch["feat"]), self.critic(batch["feat"]).squeeze(-1)


def build_policy(arch: str, k: int, cfg: dict) -> nn.Module:
    """``arch`` in {'sage', 'gat', 'mlp'}; sizes come from cfg['model']."""
    node_dim = 5 if cfg["env"]["include_pagerank"] else 4
    m, use_mask = cfg["model"], cfg["rl"]["use_action_mask"]
    if arch == "mlp":
        return MLPPolicy(node_dim, k, m["mlp_hidden"], use_mask=use_mask)
    return GNNPolicy(node_dim, k, m["hidden"], m["layers"], m["head_hidden"], conv=arch,
                     gat_heads=m["gat_heads"], use_mask=use_mask)


def count_parameters(model: nn.Module, actor_only: bool = False) -> int:
    """Trainable parameters. ``actor_only`` excludes the critic (not needed at inference)."""
    return sum(p.numel() for name, p in model.named_parameters()
               if p.requires_grad and not (actor_only and name.startswith("critic.")))
