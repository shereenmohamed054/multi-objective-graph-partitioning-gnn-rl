import numpy as np
import pandas as pd
import pytest

from src.baselines import BASELINES
from src.evaluation import evaluate_method, pareto_front, summarize_over_seeds
from src.generators import graph_set
from src.results_io import append_jsonl, load_jsonl


def test_evaluate_method_records():
    graphs = graph_set("val", "er", 50, 3)
    recs = evaluate_method("kl", BASELINES["kl"].fn, graphs, 2, 0.1, run_seed=1,
                           graph_tags=[{"split": "val"}] * 3)
    assert len(recs) == 3
    for r in recs:
        for key in ("cut_ratio", "imbalance", "violations", "time_s", "method", "run_seed", "family", "graph_seed", "k", "split"):
            assert key in r
        assert r["time_s"] > 0 and r["method"] == "kl" and r["family"] == "er"


def test_evaluate_method_is_reproducible_apart_from_time():
    graphs = graph_set("val", "ba", 50, 3)
    a = evaluate_method("random", BASELINES["random"].fn, graphs, 4, 0.1, 2)
    b = evaluate_method("random", BASELINES["random"].fn, graphs, 4, 0.1, 2)
    strip = lambda rs: [{k: v for k, v in r.items() if k != "time_s"} for r in rs]
    assert strip(a) == strip(b)
    c = evaluate_method("random", BASELINES["random"].fn, graphs, 4, 0.1, 3)
    assert [r["cut_ratio"] for r in a] != [r["cut_ratio"] for r in c]


def test_summarize_uses_seeds_as_replicates():
    rows = []
    # seed 0: graphs have cut 0.2, 0.4 (mean 0.3);  seed 1: 0.5, 0.7 (mean 0.6)
    for seed, cuts in ((0, (0.2, 0.4)), (1, (0.5, 0.7))):
        for c in cuts:
            rows.append(dict(method="m", k=2, run_seed=seed, cut_ratio=c, imbalance=0.1, violations=0, time_s=0.01))
    s = summarize_over_seeds(rows).iloc[0]
    assert s["n_seeds"] == 2
    assert s["cut_ratio_mean"] == pytest.approx(0.45)
    assert s["cut_ratio_std"] == pytest.approx(np.std([0.3, 0.6], ddof=1))   # NOT the std over the 4 graphs


def test_summarize_single_seed_has_zero_std_and_groups_separate():
    rows = [dict(method=m, k=k, run_seed=0, cut_ratio=0.1 * k, imbalance=0, violations=0, time_s=1.0)
            for m in ("a", "b") for k in (2, 4)]
    s = summarize_over_seeds(rows)
    assert len(s) == 4 and (s["cut_ratio_std"] == 0).all() and (s["n_seeds"] == 1).all()


def test_pareto_front():
    pts = np.array([[0.1, 0.5], [0.2, 0.2], [0.5, 0.1], [0.3, 0.3], [0.2, 0.2]])
    keep = pareto_front(pts)
    assert keep.tolist() == [True, True, True, False, True]   # duplicates do not dominate each other


def test_jsonl_roundtrip_and_truncated_last_line(tmp_path):
    p = tmp_path / "sub" / "r.jsonl"
    append_jsonl(p, {"a": np.float64(1.5), "b": np.int64(2), "c": np.arange(3)})
    append_jsonl(p, [{"a": 2}, {"a": 3}])
    assert [r["a"] for r in load_jsonl(p)] == [1.5, 2, 3]
    with open(p, "a") as f:
        f.write('{"a": 9')            # simulated crash mid-write
    assert [r["a"] for r in load_jsonl(p)] == [1.5, 2, 3]
    assert load_jsonl(tmp_path / "missing.jsonl") == []
