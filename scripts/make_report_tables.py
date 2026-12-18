"""Build tables (CSV + Markdown) from whatever results exist. Nothing is typed in by hand.

    python -m scripts.make_report_tables
    python -m scripts.make_report_tables --smoke
"""
import argparse
import json

import pandas as pd

from src.experiments import _abs
from src.reporting import formatted, load_records, summary, sweep_points, to_markdown
from src.results_io import load_jsonl
from src.stats import compare_to_reference


def training_table(train_dir) -> pd.DataFrame:
    """Parameter counts and training cost, from each run's meta.json and metrics.jsonl."""
    rows = []
    for meta_path in sorted(train_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        log = load_jsonl(meta_path.parent / "metrics.jsonl")
        rows.append({"run": meta_path.parent.name, "method": meta["method"], "k": meta["k"],
                     "seed": meta["seed"], "env_steps": log[-1]["env_steps"] if log else 0,
                     "finished": bool(log) and log[-1]["update"] >= meta["updates"],
                     "train_minutes": log[-1]["train_seconds"] / 60 if log else 0.0,
                     "parameters_total": meta["parameters_total"],
                     "parameters_inference": meta["parameters_inference"], "device": meta["device"]})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="accepted for uniformity; tables are rebuilt")
    ap.add_argument("--results-dir", default=None, help="default: results/experiments")
    ap.add_argument("--train-dir", default=None, help="default: results/training")
    ap.add_argument("--out-dir", default=None, help="default: results/tables")
    args = ap.parse_args(argv)
    base = "results/_smoke" if args.smoke else "results"
    root = _abs(args.results_dir or f"{base}/experiments")
    train_dir = _abs(args.train_dir or f"{base}/training")
    out = _abs(args.out_dir or f"{base}/tables")
    out.mkdir(parents=True, exist_ok=True)

    def save(name: str, df: pd.DataFrame) -> None:
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
        (out / f"{name}.md").write_text(to_markdown(df), encoding="utf-8")
        print(f"  wrote {name}.csv / .md ({len(df)} rows)")

    for experiment, reference in (("main", "gnn_ppo"), ("ablations", "full"),
                                  ("robustness", "gnn_ppo"), ("reward_sweep", None)):
        df = load_records(root, experiment)
        if df is None:
            print(f"  no records for {experiment}: skipped")
            continue
        save(experiment, formatted(summary(df)))
        if reference:
            save(f"{experiment}_significance", compare_to_reference(df, reference))
        if experiment == "reward_sweep":
            pts = sweep_points(df)
            save("reward_sweep_pareto", pts[["k", "variant", "cut_ratio_mean", "imbalance_mean", "pareto"]])
        if experiment == "robustness":
            id_like = df[df["condition"].str.startswith(("id", "size"))]
            rt = id_like.groupby(["variant", "k", "set_n", "device"])["time_s"].mean().reset_index()
            rt["ms_per_graph"] = 1000 * rt.pop("time_s")
            save("runtime_by_size", rt)

    runs = training_table(train_dir)
    if len(runs):
        save("training_runs", runs)


if __name__ == "__main__":
    main()
