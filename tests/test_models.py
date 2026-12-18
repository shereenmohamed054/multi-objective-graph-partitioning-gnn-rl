"""Batching, hand-crafted MLP features, teacher labels."""
import networkx as nx
import numpy as np
import pytest
import torch

pytest.importorskip("torch_geometric")

from src.config import load_config
from src.generators import generate_graph
from src.models import build_policy, count_parameters, mlp_features
from src.partition_env import PartitionEnv
from src.supervised import canonical_labels


@pytest.mark.parametrize("arch", ["sage", "gat", "mlp"])
def test_batched_forward_equals_single_forward(arch):
    torch.manual_seed(0)
    policy = build_policy(arch, 4, load_config()).eval()
    samples = []
    for seed, n in ((1, 12), (2, 20), (3, 9)):
        env = PartitionEnv(k=4, graph=generate_graph("er", n, seed))
        env.reset(seed=0)
        obs, *_ = env.step(0)
        samples.append(policy.encode(obs))
    with torch.no_grad():
        logits, values = policy(policy.collate(samples, torch.device("cpu")))
        for i, s in enumerate(samples):
            li, vi = policy(policy.collate([s], torch.device("cpu")))
            torch.testing.assert_close(li[0], logits[i])
            torch.testing.assert_close(vi[0], values[i])
    assert logits.shape == (3, 4) and values.shape == (3,)
    assert 0 < count_parameters(policy, actor_only=True) < count_parameters(policy)


def test_mlp_features_neighbour_shares():
    env = PartitionEnv(k=2, epsilon=0.5, graph=nx.star_graph(3))  # node 0 is the centre, placed first
    env.reset(seed=0)
    obs, *_ = env.step(1)                       # centre -> partition 1
    share = mlp_features(obs)[5:8]              # after the 5 static features
    np.testing.assert_allclose(share, [0.0, 1.0, 0.0])


def test_canonical_labels_ignore_partition_names():
    order = np.array([2, 0, 3, 1])
    a = np.array([0, 1, 1, 0])
    np.testing.assert_array_equal(canonical_labels(a, order), canonical_labels(1 - a, order))
    assert canonical_labels(a, order)[order[0]] == 0
