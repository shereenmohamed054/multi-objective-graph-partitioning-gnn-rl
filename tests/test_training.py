"""Learning on a tiny problem, mask safety at inference, exact resume, ablation switches."""
import networkx as nx
import pytest
import torch

pytest.importorskip("torch_geometric")

from src import training
from src.config import load_config
from src.evaluation import evaluate_method
from src.generators import generate_graph
from src.learned import load_policy, make_assign_fn
from src.models import build_policy
from src.partition_env import PartitionEnv
from src.results_io import load_jsonl


def two_cliques():
    """Two 5-cliques joined by one edge: the best 2-way cut is 1 of 21 edges."""
    G = nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(5))
    G.add_edge(4, 5)
    return G


def _run(method, cfg, tmp_path, name="run", **train_kwargs):
    t = training.Trainer(method, cfg, 0, name, tmp_path / "res", tmp_path / "ck", None, "cpu")
    t.train(verbose=False, **train_kwargs)
    return t


@pytest.mark.parametrize("method", ["gnn_ppo", "mlp_ppo", "sl_sage"])
def test_learns_tiny_problem(method, tmp_path, monkeypatch):
    cfg = load_config(overrides=[
        "env.epsilon=0.0", "rl.total_steps=32000", "rl.n_envs=4", "rl.n_steps=50", "rl.minibatch_size=50",
        "rl.lr=0.003", "train.eval_every=10", "model.hidden=32", "supervised.teacher_restarts=3"])
    G = two_cliques()
    monkeypatch.setattr(training.PartitionEnv, "from_config",
                        classmethod(lambda cls, c, split="train": cls(graph=G, **c["env"])))
    monkeypatch.setattr(training, "validation_graphs", lambda c: [G])
    torch.set_num_threads(1)
    _run(method, cfg, tmp_path)
    policy, ckpt = load_policy(tmp_path / "ck" / "run" / "best.pt")
    rec = evaluate_method(method, make_assign_fn(policy, ckpt["config"]), [G], 2, 0.0, 0)[0]
    assert rec["cut_ratio"] == pytest.approx(1 / 21)
    assert rec["violations"] == 0


@pytest.mark.parametrize("arch", ["sage", "mlp", "gat"])
@pytest.mark.parametrize("k", [2, 4])
def test_mask_never_violated_at_inference(arch, k):
    torch.manual_seed(1)
    cfg = load_config(overrides=[f"env.k={k}", "env.epsilon=0.0"])
    graphs = [generate_graph(f, 23, i) for i, f in enumerate(["er", "ba", "sbm"])]
    fn = make_assign_fn(build_policy(arch, k, cfg), cfg)
    for rec in evaluate_method(arch, fn, graphs, k, 0.0, 0):
        assert rec["violations"] == 0


SMALL = ["rl.total_steps=256", "rl.n_envs=2", "rl.n_steps=32", "rl.minibatch_size=32", "rl.epochs=2",
         "train.eval_every=2", "train.checkpoint_every=1", "train.val_sizes=[20]",
         "train.val_graphs_per_set=1", "graphs.train_size_range=[15,20]", "model.hidden=16"]


@pytest.mark.parametrize("method", ["gnn_ppo", "sl_sage"])
def test_resume_matches_uninterrupted_run(method, tmp_path):
    cfg = load_config(overrides=SMALL)
    a = _run(method, cfg, tmp_path, "full")
    _run(method, cfg, tmp_path, "cut", stop_after=1)
    b = _run(method, cfg, tmp_path, "cut", resume=True)
    for key, value in a.policy.state_dict().items():
        torch.testing.assert_close(value, b.policy.state_dict()[key], rtol=0, atol=0)
    assert [r["update"] for r in load_jsonl(tmp_path / "res" / "cut" / "metrics.jsonl")] == [1, 2, 3, 4]


def test_resume_refuses_a_different_config(tmp_path):
    _run("mlp_ppo", load_config(overrides=SMALL), tmp_path, stop_after=1)
    with pytest.raises(ValueError):
        _run("mlp_ppo", load_config(overrides=SMALL + ["env.w_bal=0.5"]), tmp_path, resume=True)


def test_no_mask_ablation_really_ignores_the_mask():
    cfg = load_config(overrides=["rl.use_action_mask=false"])
    policy = build_policy("mlp", 2, cfg)
    env = PartitionEnv(k=2, epsilon=0.0, graph=nx.path_graph(4))
    env.reset(seed=0)
    for _ in range(2):
        obs, *_ = env.step(0)
    assert list(obs["action_mask"]) == [0, 1]
    assert policy.encode(obs)["mask"].tolist() == [True, True]
