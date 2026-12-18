import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.config import load_config
from src.generators import GraphSampler, generate_graph
from src.metrics import evaluate_partition
from src.partition_env import PartitionEnv
from tests.helpers import path_graph, run_random_masked


@pytest.fixture
def graph():
    return generate_graph("er", 40, 7)


def test_reset_obs_in_space_and_shapes(graph):
    env = PartitionEnv(k=3, graph=graph)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert obs["node_features"].shape == (40, 5)
    assert obs["assignment"].shape == (40, 4) and (obs["assignment"][:, 3] == 1).all()  # all unassigned
    assert obs["global_features"].shape == (5,) and (obs["global_features"] == 0).all()
    assert obs["action_mask"].tolist() == [1, 1, 1]


def test_episode_length_and_termination(graph):
    env = PartitionEnv(k=2, graph=graph)
    env.reset(seed=0)
    steps, done = 0, False
    while not done:
        _, _, done, trunc, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
        steps += 1
        assert trunc is False
    assert steps == 40 and "episode" in info
    with pytest.raises(RuntimeError):
        env.step(0)


def test_invalid_action_id_raises(graph):
    env = PartitionEnv(k=2, graph=graph)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(2)


def test_gymnasium_check_env(graph):
    check_env(PartitionEnv(k=2, graph=graph), skip_render_check=True)


def test_deterministic_given_seed(graph):
    def play(seed):
        env = PartitionEnv(k=2, graph=graph)
        env.reset(seed=seed)
        rng = np.random.default_rng(5)
        out = []
        for _ in range(40):
            _, r, d, _, _ = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
            out.append(r)
        return out
    assert play(1) == play(1)


def test_obs_tracks_assignment_and_globals():
    env = PartitionEnv(k=2, epsilon=0.5, graph=path_graph(4))
    env.reset(seed=0)
    first = int(env.order[0])
    obs, *_ = env.step(1)
    assert obs["assignment"][first].tolist() == [0.0, 1.0, 0.0]
    assert obs["global_features"][-2] == pytest.approx(0.25)          # fraction assigned
    assert obs["global_features"][1] == pytest.approx(1 / env.capacity)  # load of partition 1 / capacity
    assert obs["current_node"] == env.order[1]


def test_partition_context_ablation_hides_info(graph):
    env = PartitionEnv(k=2, graph=graph, partition_context=False)
    env.reset(seed=0)
    obs, *_ = env.step(0)
    assert (obs["assignment"] == 0).all() and (obs["global_features"] == 0).all()
    assert (obs["action_mask"] > 0).any()  # mask is still provided (it is a constraint, not a feature)


def test_all_in_one_partition_has_zero_cut():
    env = PartitionEnv(k=2, epsilon=1.0, graph=path_graph(6))   # capacity = W, so everything fits in one part
    env.reset(seed=0)
    done = False
    while not done:
        _, _, done, _, info = env.step(0)
    ep = info["episode"]
    assert ep["cut"] == 0.0 and ep["violations"] == 0 and ep["imbalance"] == pytest.approx(1.0)


def test_sampler_env_varies_graphs_and_rebuilds_space():
    sampler = GraphSampler("train", ["er", "ba", "sbm"], [30, 60])
    env = PartitionEnv(k=2, graph_sampler=sampler)
    sizes = set()
    for s in range(12):
        obs, info = env.reset(seed=s)
        assert env.observation_space.contains(obs)
        sizes.add(info["n"])
    assert len(sizes) > 3


def test_reset_with_explicit_graph_option(graph):
    env = PartitionEnv(k=2, graph_sampler=GraphSampler("train", ["er"], [30, 40]))
    obs, info = env.reset(seed=0, options={"graph": graph})
    assert info["n"] == 40


def test_feature_noise_changes_obs_not_metrics(graph):
    clean = PartitionEnv(k=2, graph=graph)
    noisy = PartitionEnv(k=2, graph=graph, feature_noise_std=0.3)
    oc, _ = clean.reset(seed=0)
    on, _ = noisy.reset(seed=0)
    assert not np.allclose(oc["node_features"], on["node_features"])
    on2, _ = noisy.reset(seed=0)
    assert np.allclose(on["node_features"], on2["node_features"])      # noise is seeded
    rng = np.random.default_rng(0)
    _, infos = run_random_masked(noisy, rng)
    ep = infos[-1]["episode"]
    ref = evaluate_partition(graph, ep["assignment"], 2, 0.1)
    assert ep["cut"] == ref["cut"]                                       # metrics use the TRUE graph


def test_from_config_builds_working_env():
    cfg = load_config(overrides=["env.k=4"])
    env = PartitionEnv.from_config(cfg)
    assert env.k == 4
    obs, _ = env.reset(seed=3)
    assert env.observation_space.contains(obs)
    assert 50 <= env.gd.n <= 100


def test_episode_metrics_match_independent_evaluation(graph):
    env = PartitionEnv(k=4, graph=graph)
    _, infos = run_random_masked(env, np.random.default_rng(1))
    ep = infos[-1]["episode"]
    ref = evaluate_partition(graph, ep["assignment"], 4, 0.1)
    for key in ("cut", "cut_ratio", "imbalance", "violations", "loads"):
        assert ep[key] == pytest.approx(ref[key])
    assert env.cut == pytest.approx(ep["cut"])  # incremental cut == recomputed cut
