"""Run the classical baselines on a fixed set of graphs and save incremental results.

Run from the repository root (same command on Windows, Linux and Colab):
    python -m scripts.evaluate_baselines --smoke                       # tiny, seconds
    python -m scripts.evaluate_baselines                               # sample run on the VALIDATION split
    python -m scripts.evaluate_baselines --resume                      # continue after an interruption

Outputs (in --out-dir, default results/baselines_sample/):
    records.jsonl   one line per (method, k, run_seed, graph), appended as soon as it is computed
    summary.csv     mean/std across run seeds
    meta.json       config, arguments, library versions, hardware, OS
Do NOT tune anything on the test split; this script defaults to ``--split val``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.baselines import BASELINES
from src.config import load_config
from src.evaluation import evaluate_method, summarize_over_seeds
from src.generators import graph_set
from src.results_io import append_jsonl, load_jsonl, write_json
from src.utils import PROJECT_ROOT, collect_environment_info, seed_everything


def build_graphs(cfg: dict, split: str, families: list[str], sizes: list[int], per_set: int):
    graphs, tags = [], []
    for fam in families:
        for n in sizes:
            for i, G in enumerate(graph_set(split, fam, n, per_set, cfg["graphs"])):
                graphs.append(G)
                tags.append({"set_family": fam, "set_n": n, "split": split})
    return graphs, tags


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="config overrides")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--families", nargs="*", default=None, help="default: graphs.train_families")
    ap.add_argument("--sizes", nargs="*", type=int, default=[50, 100])
    ap.add_argument("--graphs-per-set", type=int, default=10, help="graphs per (family, size); max 100")
    ap.add_argument("--k", nargs="*", type=int, default=[2, 4])
    ap.add_argument("--seeds", type=int, default=5, help="run seeds for stochastic methods")
    ap.add_argument("--methods", nargs="*", default=list(BASELINES), choices=list(BASELINES))
    ap.add_argument("--out-dir", default="results/baselines_sample")
    ap.add_argument("--resume", action="store_true", help="skip (method,k,seed) combos already complete")
    ap.add_argument("--overwrite", action="store_true", help="delete existing results in --out-dir first")
    ap.add_argument("--smoke", action="store_true", help="tiny run for testing: 2 graphs/set, 2 seeds, n=50")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    families = args.families or cfg["graphs"]["train_families"]
    sizes, per_set, n_seeds = args.sizes, args.graphs_per_set, args.seeds
    if args.smoke:
        sizes, per_set, n_seeds = [50], 2, 2
    eps = cfg["env"]["epsilon"]
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    rec_path = out_dir / "records.jsonl"
    if rec_path.exists() and not (args.resume or args.overwrite):
        sys.exit(f"{rec_path} exists. Use --resume to continue or --overwrite to start over.")
    if args.overwrite and rec_path.exists():
        rec_path.unlink()

    graphs, tags = build_graphs(cfg, args.split, families, sizes, per_set)
    write_json(out_dir / "meta.json", {
        "script": "evaluate_baselines", "args": vars(args), "epsilon": eps, "n_graphs": len(graphs),
        "families": families, "sizes": sizes, "environment": collect_environment_info(), "config": cfg,
    })
    print(f"{len(graphs)} graphs from split={args.split}: families={families}, sizes={sizes}, eps={eps}")

    done: dict[tuple, int] = {}
    for r in load_jsonl(rec_path) if args.resume else []:
        key = (r["method"], r["k"], r["run_seed"])
        done[key] = done.get(key, 0) + 1

    for k in args.k:
        for name in args.methods:
            b = BASELINES[name]
            for run_seed in range(n_seeds if b.stochastic else 1):
                key = (name, k, run_seed)
                if done.get(key, 0) >= len(graphs):
                    print(f"  skip (already done) {key}")
                    continue
                if done.get(key, 0):  # partial chunk from a crash: drop it by rewriting without it
                    kept = [r for r in load_jsonl(rec_path) if (r["method"], r["k"], r["run_seed"]) != key]
                    rec_path.unlink()
                    append_jsonl(rec_path, kept)
                seed_everything(run_seed)
                try:
                    recs = evaluate_method(name, b.fn, graphs, k, eps, run_seed, tags)
                except NotImplementedError as e:
                    print(f"  {name} k={k}: not applicable ({e})")
                    break
                append_jsonl(rec_path, recs)  # saved per (method, k, seed)
                print(f"  done {name:9s} k={k} seed={run_seed}")

    df = pd.DataFrame(load_jsonl(rec_path))
    summary = summarize_over_seeds(df, ["k", "method"])
    summary.to_csv(out_dir / "summary.csv", index=False)
    show = pd.DataFrame({
        "k": summary["k"], "method": summary["method"], "n_seeds": summary["n_seeds"],
        "cut_ratio": [f"{m:.3f} ± {s:.3f}" for m, s in zip(summary.cut_ratio_mean, summary.cut_ratio_std)],
        "imbalance": [f"{m:.3f} ± {s:.3f}" for m, s in zip(summary.imbalance_mean, summary.imbalance_std)],
        "violations": [f"{m:.2f}" for m in summary.violations_mean],
        "ms/graph": [f"{1000 * m:.2f}" for m in summary.time_s_mean],
    })
    print("\n" + show.to_string(index=False))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
