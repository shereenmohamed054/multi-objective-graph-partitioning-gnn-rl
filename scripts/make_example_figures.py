"""Illustration figures: how the partitioners and the agent behave on ONE test graph.

  example_<family>_n<n>_k<k>_idx<i>.png : the same graph partitioned by each method (cut edges in red)
  steps_<method>_...png                 : the agent assigning nodes one by one (grey = not yet placed)

The graph is picked by a fixed index (default 0), NOT chosen for how good it looks, and a single graph is an
illustration, never evidence: the evidence is in the tables. Learned methods need trained checkpoints
(checkpoints/<method>_k<k>_seed<seed>/best.pt); a missing one is skipped with a message.

    python -m scripts.make_example_figures --smoke                           # untrained network, pipeline check
    python -m scripts.make_example_figures --family sbm --n 60 --k 2 --seed 0
    python -m scripts.make_example_figures --family rgg --n 100 --k 4 --methods kl spectral gnn_ppo
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from src.baselines import BASELINES
from src.config import load_config
from src.experiments import _abs
from src.generators import generate_graph, graph_seed
from src.graph_data import as_graph_data
from src.learned import greedy_actions, load_policy, make_assign_fn
from src.metrics import evaluate_partition
from src.models import build_policy
from src.partition_env import PartitionEnv

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
LEARNED = ("gnn_ppo", "mlp_ppo", "sl_sage", "gat_ppo")


def align_colours(assignment: np.ndarray, reference: np.ndarray, k: int) -> np.ndarray:
    """Rename partitions so that colours match the reference as far as possible (names are arbitrary)."""
    overlap = np.zeros((k, k))
    for a, r in zip(assignment, reference):
        overlap[a, r] += 1
    rows, cols = linear_sum_assignment(-overlap)
    mapping = dict(zip(rows, cols))
    return np.array([mapping[int(a)] for a in assignment])


def draw(ax, G: nx.Graph, pos: dict, colours: list, cut_edges: set, title: str, big: int | None = None) -> None:
    uncut = [e for e in G.edges if frozenset(e) not in cut_edges]
    nx.draw_networkx_edges(G, pos, edgelist=uncut, ax=ax, width=0.5, edge_color="#bbbbbb")
    if cut_edges:
        nx.draw_networkx_edges(G, pos, edgelist=[e for e in G.edges if frozenset(e) in cut_edges], ax=ax,
                               width=1.1, edge_color="#d62728")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colours, node_size=40, linewidths=0.4, edgecolors="white")
    if big is not None:
        nx.draw_networkx_nodes(G, pos, nodelist=[big], ax=ax, node_color=[colours[big]], node_size=170,
                               linewidths=2.0, edgecolors="black")
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def load_learned(name: str, k: int, seed: int, ckpt_dir: Path, smoke: bool):
    """(policy, config) from checkpoints/<name>_k<k>_seed<seed>/best.pt, or None when it does not exist."""
    path = ckpt_dir / f"{name}_k{k}_seed{seed}" / "best.pt"
    if path.exists():
        policy, ckpt = load_policy(path)
        return policy.eval(), ckpt["config"]
    if smoke:  # no training in a pipeline check: an untrained network stands in
        cfg = load_config(overrides=[f"env.k={k}"])
        torch.manual_seed(0)
        return build_policy("sage" if name != "mlp_ppo" else "mlp", k, cfg).eval(), cfg
    print(f"  skipped {name}: {path} not found")
    return None


def comparison_figure(G, gd, methods, k, seed, ckpt_dir, eps, smoke, suptitle):
    pos = nx.spring_layout(G, seed=0, iterations=200)
    panels, reference = [], None
    for name in methods:
        if name in BASELINES:
            assignment = BASELINES[name].fn(gd, k, eps, seed)
            label = name
        elif name in LEARNED:
            loaded = load_learned(name, k, seed, ckpt_dir, smoke)
            if loaded is None:
                continue
            policy, cfg = loaded
            assignment = make_assign_fn(policy, cfg, "cpu")(gd, k, eps, seed)
            label = name + (" (UNTRAINED, smoke)" if not (ckpt_dir / f"{name}_k{k}_seed{seed}").exists() else "")
        else:
            print(f"  skipped unknown method {name!r}")
            continue
        reference = assignment if reference is None else reference
        assignment = align_colours(assignment, reference, k)
        panels.append((label, assignment, evaluate_partition(gd, assignment, k, eps)))
    cols = min(4, len(panels))
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.8 * rows + 0.6), squeeze=False)
    cut_sets = {}
    for ax, (label, a, m) in zip(axes.ravel(), panels):
        cut = {frozenset((u, v)) for u, v in G.edges if a[u] != a[v]}
        cut_sets[label] = cut
        draw(ax, G, pos, [PALETTE[int(p)] for p in a], cut,
             f"{label}\ncut ratio {m['cut_ratio']:.3f} | imbalance {m['imbalance']:.3f}")
        print(f"  {label:28s} cut_ratio {m['cut_ratio']:.3f}  imbalance {m['imbalance']:.3f}  violations {m['violations']}")
    for ax in axes.ravel()[len(panels):]:
        ax.set_axis_off()
    fig.suptitle(suptitle + "\nred = cut edges; colours = partitions", fontsize=10)
    fig.tight_layout()
    return fig, len(panels)


def steps_figure(G, gd, name, k, seed, ckpt_dir, cfg_env, smoke, suptitle):
    loaded = load_learned(name, k, seed, ckpt_dir, smoke)
    if loaded is None:
        return None
    policy, cfg = loaded
    env = PartitionEnv(graph=G, **{**cfg["env"], "k": k})
    obs, _ = env.reset(seed=seed)
    snapshots, marks = [], {int(round(f * gd.n)) for f in (0.0, 0.25, 0.5, 0.75)}
    done = False
    while not done:
        if env.t in marks:
            snapshots.append((env.t, env.assignment.copy(), int(env.order[env.t])))
        obs, _, done, _, info = env.step(int(greedy_actions(policy, [obs], torch.device("cpu"))[0]))
    snapshots.append((gd.n, info["episode"]["assignment"], None))
    pos = nx.spring_layout(G, seed=0, iterations=200)
    fig, axes = plt.subplots(1, len(snapshots), figsize=(3.6 * len(snapshots), 4.2), squeeze=False)
    for ax, (t, a, cur) in zip(axes[0], snapshots):
        colours = ["#d9d9d9" if p < 0 else PALETTE[int(p)] for p in a]
        placed = a >= 0
        cut = {frozenset((u, v)) for u, v in G.edges if placed[u] and placed[v] and a[u] != a[v]}
        draw(ax, G, pos, colours, cut, f"{t} of {gd.n} nodes placed" + ("\n(black ring = node being placed)" if cur is not None else "\n(final)"), cur)
    fig.suptitle(suptitle + "\ngrey = not yet placed; red = cut edges among placed nodes", fontsize=10)
    fig.tight_layout()
    return fig


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", default="sbm", choices=["er", "ba", "sbm", "rgg", "ws"])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--index", type=int, default=0, help="which graph of the split (fixed, not hand-picked)")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--seed", type=int, default=0, help="training seed of the checkpoints to load")
    ap.add_argument("--methods", nargs="*", default=["random", "greedy", "kl", "spectral", "mlp_ppo", "sl_sage", "gnn_ppo"])
    ap.add_argument("--steps-method", default="gnn_ppo", help="learned method shown step by step ('none' to skip)")
    ap.add_argument("--checkpoint-dir", default=None, help="default: checkpoints")
    ap.add_argument("--out-dir", default=None, help="default: figures")
    ap.add_argument("--smoke", action="store_true", help="use an untrained network when no checkpoint exists")
    ap.add_argument("--resume", action="store_true", help="accepted for uniformity; figures are redrawn")
    args = ap.parse_args(argv)

    cfg = load_config()
    out = _abs(args.out_dir or ("results/_smoke/figures" if args.smoke else "figures"))
    ckpt_dir = _abs(args.checkpoint_dir or "checkpoints")
    out.mkdir(parents=True, exist_ok=True)
    G = generate_graph(args.family, args.n, graph_seed(args.split, args.family, args.n, args.index), cfg["graphs"])
    gd = as_graph_data(G)
    tag = f"{args.family}_n{args.n}_k{args.k}_idx{args.index}"
    title = (f"{args.split} graph {args.family}, n={args.n}, k={args.k}, index {args.index} "
             f"(one graph, fixed index: an illustration, not a result)")
    print(f"{title}: {gd.n} nodes, {len(gd.edge_u)} edges")

    fig, n_panels = comparison_figure(G, gd, args.methods, args.k, args.seed, ckpt_dir,
                                      cfg["env"]["epsilon"], args.smoke, title)
    fig.savefig(out / f"example_{tag}.png", dpi=200)
    plt.close(fig)
    print(f"  wrote example_{tag}.png ({n_panels} panels)")
    if args.steps_method != "none":
        fig = steps_figure(G, gd, args.steps_method, args.k, args.seed, ckpt_dir, cfg["env"], args.smoke, title)
        if fig is not None:
            fig.savefig(out / f"steps_{args.steps_method}_{tag}.png", dpi=200)
            plt.close(fig)
            print(f"  wrote steps_{args.steps_method}_{tag}.png")


if __name__ == "__main__":
    main()
