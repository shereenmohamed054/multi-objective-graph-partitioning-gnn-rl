import numpy as np
import pytest

from src.generators import generate_graph
from src.graph_data import GraphData
from src.metrics import edge_cut_weight
from src.partition_env import PartitionEnv
from tests.helpers import path_graph, run_random_masked


def test_delta_cut_matches_brute_force():
    G = generate_graph("sbm", 50, 3)
    gd = GraphData.from_networkx(G)
    env = PartitionEnv(k=3, graph=G)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    prev_cut, done = 0.0, False
    while not done:
        _, _, done, _, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        new_cut = edge_cut_weight(gd, env.assignment)
        assert info["delta_cut"] == pytest.approx(new_cut - prev_cut)
        prev_cut = new_cut


@pytest.mark.parametrize("k", [2, 4])
def test_rewards_telescope_to_final_metrics(k):
    rng = np.random.default_rng(2)
    for seed in range(8):
        G = generate_graph(["er", "ba", "sbm"][seed % 3], int(rng.integers(40, 90)), seed)
        env = PartitionEnv(k=k, epsilon=0.1, w_cut=2.0, w_bal=3.0, graph=G)
        rewards, infos = run_random_masked(env, rng, seed)
        ep = infos[-1]["episode"]
        assert sum(i["r_cut"] for i in infos) == pytest.approx(-2.0 * ep["cut_ratio"])
        assert sum(i["r_bal"] for i in infos) == pytest.approx(-3.0 * ep["imbalance"])
        assert sum(rewards) == pytest.approx(ep["return_total"])
        assert ep["return_cut"] == pytest.approx(-2.0 * ep["cut_ratio"])
        assert ep["return_bal"] == pytest.approx(-3.0 * ep["imbalance"])


def test_weights_scale_components():
    G = generate_graph("er", 40, 1)
    a = PartitionEnv(k=2, w_cut=1.0, w_bal=1.0, graph=G)
    b = PartitionEnv(k=2, w_cut=2.0, w_bal=0.5, graph=G)
    _, ia = run_random_masked(a, np.random.default_rng(4), 0)
    _, ib = run_random_masked(b, np.random.default_rng(4), 0)  # same actions
    assert ib[-1]["episode"]["return_cut"] == pytest.approx(2.0 * ia[-1]["episode"]["return_cut"])
    assert ib[-1]["episode"]["return_bal"] == pytest.approx(0.5 * ia[-1]["episode"]["return_bal"])


def test_perfect_balance_has_zero_balance_penalty_and_known_cut_reward():
    env = PartitionEnv(k=2, epsilon=0.0, graph=path_graph(4), node_order="index")
    env.reset(seed=0)
    for a in (0, 0, 1, 1):                       # cut = 1 of 3 edges
        _, _, done, _, info = env.step(a)
    ep = info["episode"]
    assert ep["return_bal"] == 0.0 and ep["imbalance"] == 0.0
    assert ep["return_cut"] == pytest.approx(-1 / 3)


def test_terminal_bonus_only_without_violations():
    G = path_graph(4)
    ok = PartitionEnv(k=2, epsilon=0.0, terminal_bonus=5.0, graph=G, node_order="index")
    ok.reset(seed=0)
    for a in (0, 0, 1, 1):
        _, r, done, _, info = ok.step(a)
    assert info["r_bonus"] == 5.0
    bad = PartitionEnv(k=2, epsilon=0.0, terminal_bonus=5.0, graph=G, node_order="index")
    bad.reset(seed=0)
    for a in (0, 0, 0, 1):                        # third node overflows capacity 2 (mask ignored)
        _, r, done, _, info = bad.step(a)
    assert info["r_bonus"] == 0.0 and info["episode"]["violations"] == 1


def test_all_components_are_in_info_each_step():
    env = PartitionEnv(k=2, graph=generate_graph("er", 30, 1))
    env.reset(seed=0)
    _, r, _, _, info = env.step(0)
    for key in ("r_cut", "r_bal", "r_viol", "r_bonus", "delta_cut", "delta_imbalance"):
        assert key in info
    assert r == pytest.approx(info["r_cut"] + info["r_bal"] + info["r_viol"] + info["r_bonus"])
