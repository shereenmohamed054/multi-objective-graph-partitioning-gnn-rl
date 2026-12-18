"""Significance tests. Read the caveats before quoting any p-value.

paired_by_graph : average each graph's metric over seeds, then compare two variants on the SAME graphs
                  (Wilcoxon signed-rank, bootstrap CI of the mean difference). It describes these trained
                  models on graphs from this generator; it does NOT capture training-seed variability.
welch_by_seed   : one value per seed (mean over graphs), Welch t-test. Captures seed variability but has
                  very low power with 5 seeds.
holm            : Holm-Bonferroni correction for the number of comparisons in one table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

GRAPH_KEYS = ["set_family", "set_n", "graph_index"]


def holm(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def paired_by_graph(df: pd.DataFrame, a: str, b: str, metric: str, n_boot: int = 10_000) -> dict:
    """Differences are a - b, so for cut_ratio / imbalance a NEGATIVE value favours a."""
    means = df.groupby(["variant"] + GRAPH_KEYS)[metric].mean()
    x, y = means.loc[a].align(means.loc[b], join="inner")
    diff = (x - y).to_numpy()
    nonzero = np.abs(diff) > 1e-12
    p = float(stats.wilcoxon(diff[nonzero]).pvalue) if nonzero.any() else 1.0
    boot = np.random.default_rng(0).choice(diff, size=(n_boot, len(diff))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n_graphs": len(diff), "mean_diff": float(diff.mean()), "ci95_low": float(lo),
            "ci95_high": float(hi), "a_better": int((diff < -1e-12).sum()),
            "b_better": int((diff > 1e-12).sum()), "p_wilcoxon": p}


def welch_by_seed(df: pd.DataFrame, a: str, b: str, metric: str) -> float:
    """NaN if either side has fewer than 2 seeds (deterministic method) or neither side varies."""
    per_seed = df.groupby(["variant", "run_seed"])[metric].mean()
    x, y = per_seed.loc[a].to_numpy(), per_seed.loc[b].to_numpy()
    if len(x) < 2 or len(y) < 2 or (np.ptp(x) == 0 and np.ptp(y) == 0):
        return float("nan")
    return float(stats.ttest_ind(x, y, equal_var=False).pvalue)


def compare_to_reference(df: pd.DataFrame, reference: str, metrics=("cut_ratio", "imbalance")) -> pd.DataFrame:
    """Reference variant against every other one, per condition and k; Holm over the whole table."""
    rows = []
    for (cond, k), sub in df.groupby(["condition", "k"]):
        if reference not in set(sub["variant"]):
            continue
        for other in sorted(set(sub["variant"]) - {reference}):
            for metric in metrics:
                rows.append({"condition": cond, "k": k, "a": reference, "b": other, "metric": metric,
                             **paired_by_graph(sub, reference, other, metric),
                             "p_welch_seeds": welch_by_seed(sub, reference, other, metric)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p_wilcoxon"])
    return out
