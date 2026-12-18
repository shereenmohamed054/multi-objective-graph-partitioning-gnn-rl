"""Train the learned methods.

Run from the repository root (same command on Windows, Linux and Colab):
    python -m scripts.train --smoke                                   # all methods, tiny, CPU
    python -m scripts.train --method gnn_ppo --k 2 4 --seeds 0 1 2 3 4 --resume
    # ablations: config overrides plus a tag that names the run
    python -m scripts.train --method gnn_ppo --tag nocontext --set env.partition_context=false
    python -m scripts.train --method gnn_ppo --tag nomask --set rl.use_action_mask=false env.violation_penalty=1.0

``--resume`` skips finished runs and continues interrupted ones from resume.pt.
On Colab point --results-dir / --checkpoint-dir at Google Drive.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

from src.config import load_config
from src.evaluation import evaluate_method, summarize_over_seeds
from src.learned import load_policy, make_assign_fn
from src.training import METHODS, Trainer, num_updates, resolve_device, validation_graphs
from src.utils import PROJECT_ROOT

SMOKE_OVERRIDES = [
    "rl.total_steps=1536", "rl.n_envs=4", "rl.n_steps=128", "rl.minibatch_size=128", "rl.epochs=2",
    "train.eval_every=3", "train.val_graphs_per_set=1", "train.val_sizes=[50]",
    "graphs.train_size_range=[30,50]", "supervised.teacher_restarts=1",
]


def _abs(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", nargs="*", default=None, choices=list(METHODS),
                    help="default: gnn_ppo (with --smoke: all methods)")
    ap.add_argument("--k", nargs="*", type=int, default=[2])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="config overrides")
    ap.add_argument("--tag", default="", help="run-name suffix; required with --set (except with --smoke)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--results-dir", default=None, help="default: results/training")
    ap.add_argument("--checkpoint-dir", default=None, help="default: checkpoints")
    ap.add_argument("--log-dir", default="runs", help="TensorBoard directory")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny run that only checks the pipeline works")
    args = ap.parse_args()

    if args.set and not args.tag and not args.smoke:
        sys.exit("--set changes the experiment: give it a name with --tag")
    if args.threads:
        torch.set_num_threads(args.threads)
    methods = args.method or (list(METHODS) if args.smoke else ["gnn_ppo"])
    results_dir = _abs(args.results_dir or ("results/_smoke/training" if args.smoke else "results/training"))
    ckpt_dir = _abs(args.checkpoint_dir or ("checkpoints/_smoke" if args.smoke else "checkpoints"))
    log_dir = _abs("runs/_smoke" if args.smoke and args.log_dir == "runs" else args.log_dir)
    device = resolve_device(args.device)

    records = []
    for k in args.k:
        for method in methods:
            for seed in args.seeds:
                overrides = (SMOKE_OVERRIDES if args.smoke else []) + [f"env.k={k}", f"seed={seed}"] + args.set
                cfg = load_config(args.config, overrides)
                name = f"{method}{'_' + args.tag if args.tag else ''}_k{k}_seed{seed}"
                final = ckpt_dir / name / "final.pt"
                exists = (ckpt_dir / name).exists()
                if exists and not (args.resume or args.overwrite or args.smoke):
                    sys.exit(f"{ckpt_dir / name} exists. Use --resume or --overwrite.")
                if exists and (args.overwrite or (args.smoke and not args.resume)):
                    shutil.rmtree(ckpt_dir / name)
                    shutil.rmtree(log_dir / name, ignore_errors=True)
                print(f"== {name} on {device} ({num_updates(cfg)} updates)")
                if args.resume and final.exists():
                    saved = load_policy(final)[1]["config"]
                    if saved != cfg:
                        sys.exit(f"{name} finished with a different config; use another --tag or --overwrite")
                    print("  already finished")
                else:
                    Trainer(method, cfg, seed, name, results_dir, ckpt_dir, log_dir, str(device)).train(args.resume)
                # sanity check through the common evaluation interface (VALIDATION graphs)
                policy, ckpt = load_policy(ckpt_dir / name / "best.pt", device)
                fn = make_assign_fn(policy, ckpt["config"], device)
                recs = evaluate_method(method, fn, validation_graphs(cfg), k, cfg["env"]["epsilon"], seed)
                records.extend(recs)

    print("\nValidation summary of best checkpoints (development numbers, NOT final results):")
    summary = summarize_over_seeds(records, ["k", "method"])
    cols = ["k", "method", "n_seeds", "cut_ratio_mean", "cut_ratio_std", "imbalance_mean",
            "violations_mean", "time_s_mean"]
    print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if args.smoke:
        print("\nSMOKE run: far too short to learn anything; these numbers only show the pipeline works.")


if __name__ == "__main__":
    main()
