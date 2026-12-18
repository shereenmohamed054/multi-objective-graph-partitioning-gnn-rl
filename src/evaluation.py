"""Method-agnostic evaluation: run ANY ``assign_fn`` on a list of graphs and aggregate properly.

``assign_fn(gd, k, epsilon, seed) -> assignment`` is the common interface. Classical baselines
(src/baselines.py) already follow it; in Stage 3 the learned policies get a thin wrapper.

Per-graph inference time (``time_s``) is wall-clock for ``assign_fn`` only (the NetworkX -> GraphData
conversion is done beforehand, for every method alike). For RL methods that includes feature computation
and all policy forward passes, i.e. everything from GraphData to a finished assignment.

Statistics: the unit of replication is the RUN SEED, not the graph. Metrics are first averaged over the
evaluation graphs inside each run seed, then mean and sample std (ddof=1) are taken ACROSS run seeds.
Deterministic methods have a single run, so their std is reported as 0 with n_seeds = 1 (it means "no
run-to-run variability", not "perfect certainty").
"""
from __future__ import annotations

import time
from typing import Callable, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from src.graph_data import GraphData, GraphLike, as_graph_data
from src.metrics import evaluate_partition

AssignFn = Callable[[GraphData, int, float, int], np.ndarray]

METRIC_COLUMNS = ("cut_ratio", "imbalance", "violations", "time_s")


def evaluate_method(method: str, assign_fn: AssignFn, graphs: Sequence[GraphLike], k: int,
                    epsilon: float, run_seed: int, graph_tags: Sequence[dict] | None = None) -> list[dict]:
    """One record per graph. ``method_seed = run_seed * 100_000 + graph_index`` keeps graphs independent."""
    records = []
    for idx, g in enumerate(graphs):
        gd = as_graph_data(g)
        t0 = time.perf_counter()
        assignment = assign_fn(gd, k, epsilon, run_seed * 100_000 + idx)
        elapsed = time.perf_counter() - t0
        rec = evaluate_partition(gd, assignment, k, epsilon)
        rec.pop("loads", None)
        rec.update(method=method, run_seed=run_seed, graph_index=idx, time_s=elapsed, epsilon=epsilon)
        if isinstance(g, nx.Graph):
            rec.update(family=g.graph.get("family"), graph_seed=g.graph.get("seed"))
        if graph_tags is not None:
            rec.update(graph_tags[idx])
        records.append(rec)
    return records


def summarize_over_seeds(records: Sequence[dict] | pd.DataFrame,
                         group_cols: Sequence[str] = ("method", "k"),
                         metrics: Sequence[str] = METRIC_COLUMNS) -> pd.DataFrame:
    """Mean and std across run seeds (see module docstring). Returns one row per group."""
    df = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    group_cols = list(group_cols)
    per_seed = df.groupby(group_cols + ["run_seed"], dropna=False)[list(metrics)].mean().reset_index()
    rows = []
    for key, sub in per_seed.groupby(group_cols, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        row["n_seeds"] = len(sub)
        for m in metrics:
            row[f"{m}_mean"] = sub[m].mean()
            row[f"{m}_std"] = sub[m].std(ddof=1) if len(sub) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def pareto_front(points: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows when EVERY column is to be minimised.
    A point is dominated if another is <= in all objectives and < in at least one."""
    pts = np.asarray(points, dtype=float)
    keep = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        dominated = np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)
        if dominated.any():
            keep[i] = False
    return keep
