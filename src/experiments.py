"""Shared machinery of the experiment scripts: evaluation conditions, training on demand, and
incremental, resumable evaluation on the TEST split.

A "chunk" is one (condition, variant, k, run_seed). A chunk is written after all its graphs are done;
--resume keeps complete chunks and recomputes partial ones.

Topology perturbation: the method SEES the perturbed graph. PRIMARY metrics (cut_ratio, imbalance) are
computed on that perturbed graph (the topology has changed, so it is the graph to be partitioned).
``cut_ratio_original`` scores the same assignment on the unperturbed graph (the reading in which the
perturbation is an observation error). Both are always saved.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import yaml

from src.baselines import BASELINES
from src.config import load_config
from src.evaluation import evaluate_method
from src.generators import graph_set, perturb_topology
from src.graph_data import as_graph_data
from src.learned import load_policy, make_assign_fn
from src.metrics import cut_ratio
from src.results_io import append_jsonl, load_jsonl, write_json
from src.training import Trainer, resolve_device
from src.utils import PROJECT_ROOT, collect_environment_info, seed_everything


@dataclass(frozen=True)
class Job:
    variant: str                      # label used in tables and plots
    method: str                       # baseline name or learned method name
    learned: bool = False
    tag: str = ""                     # run-name suffix of learned variants
    overrides: tuple = field(default=())


@dataclass(frozen=True)
class Condition:
    name: str
    families: tuple
    sizes: tuple
    env: tuple = field(default=())    # env overrides at inference, e.g. (("feature_noise_std", 0.1),)
    perturb: float = 0.0
    learned_only: bool = False        # baselines ignore node features, so noise cannot affect them


# ------------------------------------------------------------------ command line
def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--smoke", action="store_true", help="tiny run that only checks the pipeline")
    ap.add_argument("--resume", action="store_true", help="keep finished chunks")
    ap.add_argument("--overwrite", action="store_true", help="delete this experiment's EVALUATION records")
    ap.add_argument("--dry-run", action="store_true", help="list the trainings needed, then stop")
    ap.add_argument("--skip-training", action="store_true", help="fail instead of training a missing model")
    ap.add_argument("--k", nargs="*", type=int, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--graphs-per-set", type=int, default=None)
    ap.add_argument("--train-device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--eval-device", default="cpu", help="cpu by default: fair timing against CPU baselines")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-dir", default=None, help="default: results/experiments")
    ap.add_argument("--train-dir", default=None, help="default: results/training")
    ap.add_argument("--checkpoint-dir", default=None, help="default: checkpoints")
    ap.add_argument("--log-dir", default="runs")


def _abs(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_experiments(args) -> dict:
    with open(PROJECT_ROOT / "configs" / "experiments.yaml", "r", encoding="utf-8") as f:
        ex = yaml.safe_load(f)
    ex["graphs_per_set"] = args.graphs_per_set or load_config()["eval"]["graphs_per_set"]
    if args.smoke:
        ex["seeds"] = [0, 1]
        ex["graphs_per_set"] = args.graphs_per_set or 1
        for name in ("main", "ablations", "reward_sweep", "robustness"):
            ex[name]["k"] = [2]
        ex["reward_sweep"]["w_bal"] = [0.0, 1.0]
    if args.seeds is not None:
        ex["seeds"] = args.seeds
    return ex


def paths(args) -> dict[str, Path]:
    s = args.smoke
    return {
        "out": _abs(args.out_dir or ("results/_smoke/experiments" if s else "results/experiments")),
        "train": _abs(args.train_dir or ("results/_smoke/training" if s else "results/training")),
        "ckpt": _abs(args.checkpoint_dir or ("checkpoints/_smoke" if s else "checkpoints")),
        "log": _abs("runs/_smoke" if s and args.log_dir == "runs" else args.log_dir),
    }


# ------------------------------------------------------------------ training on demand
def run_name(job: Job, k: int, seed: int) -> str:
    return f"{job.method}{'_' + job.tag if job.tag else ''}_k{k}_seed{seed}"


def train_config(job: Job, k: int, seed: int, smoke: bool) -> dict:
    from scripts.train import SMOKE_OVERRIDES

    base = SMOKE_OVERRIDES if smoke else []
    return load_config(overrides=list(base) + [f"env.k={k}", f"seed={seed}", *job.overrides])


def ensure_trained(job: Job, k: int, seed: int, args) -> Path:
    """Return best.pt of a finished run, training or resuming it first if necessary."""
    p = paths(args)
    name = run_name(job, k, seed)
    cfg = train_config(job, k, seed, args.smoke)
    folder = p["ckpt"] / name
    if (folder / "final.pt").exists():
        _, ckpt = load_policy(folder / "final.pt")
        if ckpt["config"] != cfg:
            sys.exit(f"{folder} was trained with a different config. Rename or delete it, then rerun.")
    elif args.skip_training:
        sys.exit(f"missing trained model: {folder}")
    else:
        print(f"== training {name}")
        Trainer(job.method, cfg, seed, name, p["train"], p["ckpt"], p["log"], args.train_device).train(resume=True)
    return folder / "best.pt"


# ------------------------------------------------------------------ evaluation graphs
def build_graphs(cfg: dict, cond: Condition, per_set: int, split: str = "test"):
    """(graphs the method sees, unperturbed originals, tags)."""
    seen, original, tags = [], [], []
    for fam in cond.families:
        for n in cond.sizes:
            for i, g in enumerate(graph_set(split, fam, n, per_set, cfg["graphs"])):
                h = perturb_topology(g, cond.perturb, seed=g.graph["seed"]) if cond.perturb else g
                seen.append(h)
                original.append(g)
                tags.append({"set_family": fam, "set_n": n, "split": split})
    return seen, original, tags


def id_condition(cfg: dict, smoke: bool) -> Condition:
    """In-distribution test set: training families, sizes 50 and 100, unseen graph seeds."""
    return Condition("id", tuple(cfg["graphs"]["train_families"]), (30,) if smoke else (50, 100))


def robustness_conditions(cfg: dict, smoke: bool) -> list[Condition]:
    ev = cfg["eval"]
    base = id_condition(cfg, smoke)
    fam, sizes = base.families, base.sizes
    large = (60,) if smoke else tuple(ev["larger_sizes"])
    noise = ev["noise_std"][:1] if smoke else ev["noise_std"]
    fracs = ev["perturb_fractions"][:1] if smoke else ev["perturb_fractions"]
    conds = [base]
    conds += [Condition(f"size{n}", fam, (n,)) for n in large]
    conds += [Condition(f"family_{f}", (f,), sizes) for f in ev["unseen_families"]]
    conds += [Condition(f"noise{s}", fam, sizes, env=(("feature_noise_std", float(s)),), learned_only=True)
              for s in noise]
    conds += [Condition(f"perturb{f}", fam, sizes, perturb=float(f)) for f in fracs]
    return conds


# ------------------------------------------------------------------ evaluation
def _evaluate_chunk(job: Job, fn, cond: Condition, graphs, originals, tags, k: int, eps: float,
                    seed: int) -> list[dict]:
    assignments: list[np.ndarray] = []

    def recording(gd, k_, eps_, s):
        a = fn(gd, k_, eps_, s)
        assignments.append(a)
        return a

    records = evaluate_method(job.method, recording, graphs, k, eps, seed, tags)
    for rec, original, a in zip(records, originals, assignments):
        rec.update(condition=cond.name, variant=job.variant)
        if cond.perturb:
            rec["cut_ratio_original"] = cut_ratio(as_graph_data(original), a)
    return records


def run_experiment(name: str, jobs: list[Job], conditions: list[Condition], ks: list[int], args,
                   ex: dict) -> Path:
    """Train what is missing, evaluate every chunk on the test split, save incrementally."""
    ks = args.k or ks
    seeds, per_set = ex["seeds"], ex["graphs_per_set"]
    cfg = load_config()
    out = paths(args)["out"] / name
    rec_path, meta_path = out / "records.jsonl", out / "meta.json"
    if args.threads:
        torch.set_num_threads(args.threads)

    if args.dry_run:
        needed = [run_name(j, k, s) for j in jobs if j.learned for k in ks for s in seeds]
        missing = [r for r in needed if not (paths(args)["ckpt"] / r / "final.pt").exists()]
        print(f"{name}: {len(needed)} trained models needed, {len(missing)} still to train")
        for r in missing:
            print("  ", r)
        return out

    settings = {"graphs_per_set": per_set, "smoke": args.smoke, "split": "test"}
    if args.overwrite:
        rec_path.unlink(missing_ok=True)
    elif rec_path.exists():
        if not args.resume:
            sys.exit(f"{rec_path} exists. Use --resume to continue or --overwrite to start over.")
        old = yaml.safe_load(meta_path.read_text(encoding="utf-8"))["settings"]
        if old != settings:
            sys.exit(f"{out} was created with {old}, not {settings}. Use --overwrite or another --out-dir.")

    write_json(meta_path, {"experiment": name, "settings": settings, "k": ks, "seeds": seeds,
                           "jobs": [j.__dict__ for j in jobs],
                           "conditions": [c.__dict__ for c in conditions],
                           "environment": collect_environment_info(), "config": cfg})
    eval_device = resolve_device(args.eval_device)
    records = load_jsonl(rec_path)

    for cond in conditions:
        graphs, originals, tags = build_graphs(cfg, cond, per_set)
        for k in ks:
            for job in jobs:
                if cond.learned_only and not job.learned:
                    continue
                stochastic = job.learned or BASELINES[job.method].stochastic
                for seed in (seeds if stochastic else [0]):
                    key = (cond.name, job.variant, k, seed)
                    mine = [r for r in records if (r["condition"], r["variant"], r["k"], r["run_seed"]) == key]
                    if len(mine) == len(graphs):
                        continue
                    if mine:  # partial chunk (crash while writing): rewrite the file without it
                        records = [r for r in records
                                   if (r["condition"], r["variant"], r["k"], r["run_seed"]) != key]
                        rec_path.unlink()
                        append_jsonl(rec_path, records)
                    seed_everything(seed)
                    eps = cfg["env"]["epsilon"]
                    if job.learned:
                        best = ensure_trained(job, k, seed, args)
                        policy, ckpt = load_policy(best, eval_device)
                        fn = make_assign_fn(policy, ckpt["config"], eval_device, **dict(cond.env))
                        fn(as_graph_data(nx.path_graph(8)), k, eps, 0)  # warm-up, not timed
                        seed_everything(seed)
                    else:
                        fn = BASELINES[job.method].fn
                    chunk = _evaluate_chunk(job, fn, cond, graphs, originals, tags, k, eps, seed)
                    for r in chunk:
                        r["device"] = str(eval_device) if job.learned else "cpu"
                    append_jsonl(rec_path, chunk)
                    records += chunk
                    print(f"  done {name}: {cond.name:12s} {job.variant:10s} k={k} seed={seed}")
    print(f"Saved to {rec_path}")
    return out


def baseline_jobs(names) -> list[Job]:
    return [Job(n, n) for n in names]


def learned_jobs(names) -> list[Job]:
    return [Job(n, n, learned=True) for n in names]


def experiment_parser(doc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    return ap
