"""Figures from whatever results exist: bar charts with error bars (std across seeds), Pareto plot,
learning curves, runtime versus graph size.

    python -m scripts.make_plots
    python -m scripts.make_plots --smoke
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")  # no window needed (works on Colab and in PowerShell)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments import _abs
from src.reporting import load_records, summary, sweep_points
from src.results_io import load_jsonl


def _save(fig, out, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  wrote {name}.png")


def grouped_bars(s: pd.DataFrame, group: str, metric: str, title: str, out, name: str) -> None:
    """One cluster per value of ``group``, one bar per variant; error bar = std across seeds."""
    groups = list(dict.fromkeys(s[group]))
    variants = list(dict.fromkeys(s["variant"]))
    width = 0.8 / len(variants)
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(groups) + 2), 4.5))
    for i, v in enumerate(variants):
        sub = s[s["variant"] == v].set_index(group).reindex(groups)
        x = np.arange(len(groups)) + (i - (len(variants) - 1) / 2) * width
        ax.bar(x, sub[f"{metric}_mean"], width, yerr=sub[f"{metric}_std"], capsize=2, label=v)
    ax.set_xticks(np.arange(len(groups)), [str(g) for g in groups])
    ax.set_xlabel(group)
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    _save(fig, out, name)


def learning_curves(train_dir, out) -> None:
    runs: dict[tuple, list[pd.DataFrame]] = {}
    for meta_path in sorted(train_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        log = pd.DataFrame(load_jsonl(meta_path.parent / "metrics.jsonl"))
        if "val_cost" not in log:
            continue
        variant = meta_path.parent.name.rsplit("_k", 1)[0]
        runs.setdefault((meta["k"], variant), []).append(log.dropna(subset=["val_cost"]))
    main_methods = {"gnn_ppo", "mlp_ppo", "sl_sage"}  # separate figures keep the legends readable
    for k in sorted({key[0] for key in runs}):
        for metric, group in [(m, g) for m in ("val_cut_ratio", "val_imbalance") for g in ("main", "variants")]:
            selected = {key: logs for key, logs in runs.items() if key[0] == k and (
                key[1] in main_methods if group == "main" else key[1] == "gnn_ppo" or key[1] not in main_methods)}
            if not selected:
                continue
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for (_, variant), logs in sorted(selected.items()):
                table = pd.concat([l.set_index("env_steps")[metric] for l in logs], axis=1)
                mean, std = table.mean(axis=1), table.std(axis=1, ddof=1).fillna(0.0)
                ax.plot(mean.index, mean, marker="o", ms=3, label=f"{variant} (n={len(logs)})")
                ax.fill_between(mean.index, mean - std, mean + std, alpha=0.15)
            ax.set_xlabel("environment steps")
            ax.set_ylabel(metric)
            ax.set_title(f"Learning curves (validation), k={k}")
            ax.legend(fontsize=7)
            _save(fig, out, f"learning_{group}_{metric}_k{k}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="accepted for uniformity; figures are redrawn")
    ap.add_argument("--results-dir", default=None, help="default: results/experiments")
    ap.add_argument("--train-dir", default=None, help="default: results/training")
    ap.add_argument("--out-dir", default=None, help="default: figures")
    args = ap.parse_args(argv)
    base = "results/_smoke" if args.smoke else "results"
    root = _abs(args.results_dir or f"{base}/experiments")
    train_dir = _abs(args.train_dir or f"{base}/training")
    out = _abs(args.out_dir or (f"{base}/figures" if args.smoke else "figures"))
    out.mkdir(parents=True, exist_ok=True)

    for experiment in ("main", "ablations"):
        df = load_records(root, experiment)
        if df is not None:
            s = summary(df)
            for metric in ("cut_ratio", "imbalance", "violations"):
                grouped_bars(s, "k", metric, f"{experiment}: {metric} (test)", out, f"{experiment}_{metric}")

    df = load_records(root, "robustness")
    if df is not None:
        s = summary(df)
        rank = {"id": 0, "size": 1, "family": 2, "noise": 3, "perturb": 4}
        s = s.sort_values("condition", kind="stable",  # id first, then sizes, families, noise, perturbation
                          key=lambda col: col.map(lambda c: next(r for p, r in rank.items() if c.startswith(p))))
        for k in sorted(s["k"].unique()):
            grouped_bars(s[s["k"] == k], "condition", "cut_ratio", f"Robustness, k={k} (test)", out,
                         f"robustness_cut_ratio_k{k}")
            grouped_bars(s[s["k"] == k], "condition", "imbalance", f"Robustness, k={k} (test)", out,
                         f"robustness_imbalance_k{k}")
        sized = df[df["condition"].str.startswith(("id", "size"))]
        times = sized.groupby(["variant", "set_n"])["time_s"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for v, sub in times.groupby("variant"):
            ax.plot(sub["set_n"], 1000 * sub["time_s"], marker="o", label=v)
        ax.set_yscale("log")
        ax.set_xlabel("nodes")
        ax.set_ylabel("inference time per graph (ms)")
        ax.legend(fontsize=8)
        _save(fig, out, "runtime_by_size")

    df = load_records(root, "reward_sweep")
    if df is not None:
        pts = sweep_points(df)
        for k, sub in pts.groupby("k"):
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            ax.errorbar(sub["imbalance_mean"], sub["cut_ratio_mean"], xerr=sub["imbalance_std"],
                        yerr=sub["cut_ratio_std"], fmt="o", capsize=3, color="grey")
            front = sub[sub["pareto"]].sort_values("imbalance_mean")
            ax.plot(front["imbalance_mean"], front["cut_ratio_mean"], "-o", color="C3", label="non-dominated", zorder=5)
            for _, row in sub.iterrows():
                ax.annotate(row["variant"], (row["imbalance_mean"], row["cut_ratio_mean"]), fontsize=8)
            ax.set_xlabel("imbalance (lower is better)")
            ax.set_ylabel("cut ratio (lower is better)")
            ax.set_title(f"Reward-weight trade-off, k={k} (test)")
            ax.legend()
            _save(fig, out, f"pareto_k{k}")

    learning_curves(train_dir, out)


if __name__ == "__main__":
    main()
