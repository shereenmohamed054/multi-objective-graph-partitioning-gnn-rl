"""Resumable evaluation, perturbation scoring, statistics and table building (baselines only: fast)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch_geometric")

from src.experiments import (Condition, baseline_jobs, experiment_parser, load_experiments,
                             run_experiment)
from src.reporting import formatted, summary, sweep_points, to_markdown
from src.results_io import load_jsonl
from src.stats import compare_to_reference, holm

CONDS = [Condition("id", ("er",), (20,)), Condition("perturb0.1", ("er",), (20,), perturb=0.1)]


def _run(tmp_path, *extra):
    args = experiment_parser("t").parse_args(["--out-dir", str(tmp_path), "--seeds", "0", "1",
                                              "--graphs-per-set", "3", *extra])
    out = run_experiment("x", baseline_jobs(["random", "greedy"]), CONDS, [2], args, load_experiments(args))
    return load_jsonl(out / "records.jsonl"), out / "records.jsonl"


def _strip(records):
    return sorted((r["condition"], r["variant"], r["run_seed"], r["graph_index"], r["cut_ratio"])
                  for r in records)


def test_resume_recomputes_only_partial_chunks(tmp_path):
    full, path = _run(tmp_path)
    assert len(full) == 2 * (2 + 1) * 3          # conditions x (random: 2 seeds, greedy: 1) x graphs
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:-2]) + '{"half', encoding="utf-8")
    again, _ = _run(tmp_path, "--resume")
    assert _strip(again) == _strip(full)


def test_refuses_to_mix_results(tmp_path):
    _run(tmp_path)
    with pytest.raises(SystemExit):
        _run(tmp_path)
    with pytest.raises(SystemExit):
        _run(tmp_path, "--resume", "--graphs-per-set", "2")


def test_perturbation_saves_both_scores_and_tables_build(tmp_path):
    records, _ = _run(tmp_path)
    assert all(("cut_ratio_original" in r) == (r["condition"] != "id") for r in records)
    df = pd.DataFrame(records)
    table = formatted(summary(df))
    assert len(table) == 4 and "±" in table["cut_ratio"].iloc[0]
    assert to_markdown(table).count("\n") == 6
    sig = compare_to_reference(df, "greedy")
    assert len(sig) == 4 and (sig["p_holm"] >= sig["p_wilcoxon"]).all()
    assert sig["p_welch_seeds"].isna().all()     # greedy is deterministic: one seed
    assert sweep_points(df)["pareto"].any()


def test_holm():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
