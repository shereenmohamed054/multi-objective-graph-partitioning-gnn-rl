import networkx as nx
import numpy as np
import pytest

from src.generators import generate_graph
from src.partition_env import PartitionEnv
from tests.helpers import path_graph, run_random_masked


def test_initial_mask_all_allowed():
    env = PartitionEnv(k=4, graph=generate_graph("ba", 40, 1))
    env.reset(seed=0)
    assert env.action_masks().tolist() == [1, 1, 1, 1]


def test_full_partition_is_masked():
    env = PartitionEnv(k=2, epsilon=0.0, graph=path_graph(4))     # capacity 2 per partition
    env.reset(seed=0)
    env.step(0); env.step(0)                                      # partition 0 now full
    assert env.action_masks().tolist() == [0, 1]
    env.step(1); 
    assert env.action_masks().tolist() == [0, 1]


def test_mask_zero_after_termination():
    env = PartitionEnv(k=2, epsilon=0.0, graph=path_graph(2))
    env.reset(seed=0); env.step(0); env.step(1)
    assert env.action_masks().sum() == 0


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("eps", [0.0, 0.05, 0.1])
def test_random_masked_policy_never_violates_unit_weights(k, eps):
    rng = np.random.default_rng(0)
    for seed in range(15):
        fam = ["er", "ba", "sbm", "rgg", "ws"][seed % 5]
        G = generate_graph(fam, int(rng.integers(30, 120)), seed)
        env = PartitionEnv(k=k, epsilon=eps, graph=G)
        _, infos = run_random_masked(env, rng, seed)
        ep = infos[-1]["episode"]
        assert ep["violations"] == 0 and ep["step_violations"] == 0 and ep["invalid_actions"] == 0
        assert max(ep["loads"]) <= ep["capacity"]
        assert ep["imbalance"] <= (ep["capacity"] * k / G.number_of_nodes()) - 1 + 1e-9


def test_ignoring_mask_is_logged_and_penalised():
    G = path_graph(4)
    def play(penalty):
        env = PartitionEnv(k=2, epsilon=0.0, violation_penalty=penalty, graph=G)
        env.reset(seed=0)
        for _ in range(3):  # all to partition 0: third placement overflows capacity 2
            _, r, _, _, info = env.step(0)
        return r, info
    r0, info0 = play(0.0)
    r1, info1 = play(1.0)
    assert info0["ignored_mask"] and info0["violated"] and info0["invalid_actions"] == 1
    assert info0["r_viol"] == 0.0 and info1["r_viol"] < 0.0
    assert r1 < r0


def test_weighted_deadlock_fallback_allows_least_loaded_and_logs_violation():
    G = nx.path_graph(3)
    for v in G.nodes: G.nodes[v]["weight"] = 3.0
    for u, v in G.edges: G[u][v]["weight"] = 1.0
    env = PartitionEnv(k=2, epsilon=0.0, graph=G, node_order="index")   # W=9, capacity=5
    env.reset(seed=0)
    env.step(0)                                   # load [3, 0]
    env.step(1)                                   # load [3, 3]
    assert env.action_masks().tolist() == [1, 0]  # nothing fits -> least-loaded (ties: lowest id)
    _, _, done, _, info = env.step(0)
    assert done and info["violated"] and not info["ignored_mask"]
    assert info["episode"]["violations"] == 1 and info["episode"]["step_violations"] == 1
