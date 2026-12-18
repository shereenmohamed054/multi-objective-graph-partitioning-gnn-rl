"""Load experiment records and turn them into summary tables (used by the table and plot scripts)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import pareto_front, summarize_over_seeds
from src.results_io import load_jsonl

METRICS = ["cut_ratio", "imbalance", "violations", "time_s"]


def load_records(root: Path, experiment: str) -> pd.DataFrame | None:
    records = load_jsonl(Path(root) / experiment / "records.jsonl")
    return pd.DataFrame(records) if records else None


def summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = METRICS + (["cut_ratio_original"] if "cut_ratio_original" in df else [])
    return summarize_over_seeds(df, ["condition", "k", "variant"], metrics)


def formatted(s: pd.DataFrame) -> pd.DataFrame:
    """'mean ± std' strings for the report."""
    out = s[["condition", "k", "variant", "n_seeds"]].copy()
    for col, digits, scale, name in (("cut_ratio", 3, 1, "cut_ratio"), ("imbalance", 3, 1, "imbalance"),
                                     ("violations", 2, 1, "violations"), ("time_s", 1, 1000, "ms_per_graph"),
                                     ("cut_ratio_original", 3, 1, "cut_ratio_original")):
        if f"{col}_mean" not in s:
            continue
        out[name] = [("-" if np.isnan(m) else f"{m * scale:.{digits}f} ± {sd * scale:.{digits}f}")
                     for m, sd in zip(s[f"{col}_mean"], s[f"{col}_std"])]
    return out


def sweep_points(df: pd.DataFrame) -> pd.DataFrame:
    """Mean cut ratio / imbalance per reward setting and k, with a flag for non-dominated points."""
    s = summary(df)
    s["pareto"] = False
    for _, idx in s.groupby(["condition", "k"]).groups.items():
        s.loc[idx, "pareto"] = pareto_front(s.loc[idx, ["cut_ratio_mean", "imbalance_mean"]].to_numpy())
    return s


def to_markdown(df: pd.DataFrame) -> str:
    def cell(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"
