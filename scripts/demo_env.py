"""Stage 1 demo: build a graph, run a random *masked* policy through the env, print metrics.

Run from the repository root:
    python -m scripts.demo_env --family sbm --n 60 --k 4 --seed 0
"""
from __future__ import annotations

import argparse

import numpy as np

from src.config import load_config
from src.generators import FAMILY_IDS, generate_graph
from src.partition_env import PartitionEnv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="optional YAML merged on top of configs/default.yaml")
    ap.add_argument("--family", default="er", choices=list(FAMILY_IDS))
    ap.add_argument("--n", type=int, default=60, help="number of nodes")
    ap.add_argument("--k", type=int, default=None, help="override env.k")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="config overrides, e.g. env.epsilon=0.05")
    args = ap.parse_args()

    overrides = list(args.set) + ([f"env.k={args.k}"] if args.k else [])
    cfg = load_config(args.config, overrides)
    G = generate_graph(args.family, args.n, args.seed, cfg["graphs"])
    env = PartitionEnv.from_config(cfg, graph=G)
    obs, info = env.reset(seed=args.seed)
    print(f"graph: family={args.family} n={info['n']} m={info['m']}  k={env.k}  capacity={env.capacity:.0f}")
    print(f"first 10 nodes in assignment order ({env.node_order}): {env.order[:10].tolist()}")
    print(f"obs shapes: " + ", ".join(f"{k}={getattr(v, 'shape', v)}" for k, v in obs.items()))

    rng = np.random.default_rng(args.seed)
    done = False
    while not done:
        allowed = np.flatnonzero(obs["action_mask"])
        obs, r, done, _, info = env.step(int(rng.choice(allowed)))
    ep = info["episode"]
    print("\nrandom masked policy, one episode:")
    for key in ("cut", "cut_ratio", "imbalance", "violations", "step_violations", "invalid_actions", "loads"):
        print(f"  {key:16s}= {ep[key]}")
    print("  returns (cut / bal / viol / total) = "
          f"{ep['return_cut']:.4f} / {ep['return_bal']:.4f} / {ep['return_viol']:.4f} / {ep['return_total']:.4f}")


if __name__ == "__main__":
    main()
