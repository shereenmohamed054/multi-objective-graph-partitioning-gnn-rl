import networkx as nx
import numpy as np
import pytest

from src.features import clustering_coefficients, pagerank, static_node_features
from src.generators import generate_graph
from src.graph_data import GraphData, compute_node_order


@pytest.mark.parametrize("family", ["er", "ba", "sbm", "rgg", "ws"])
def test_clustering_matches_networkx(family):
    G = generate_graph(family, 70, 4)
    ours = clustering_coefficients(GraphData.from_networkx(G))
    ref = nx.clustering(G)
    assert np.allclose(ours, [ref[v] for v in range(70)])


def test_pagerank_matches_networkx():
    G = generate_graph("ba", 60, 1)
    ours = pagerank(GraphData.from_networkx(G))
    ref = nx.pagerank(G, tol=1e-12)
    assert np.allclose(ours, [ref[v] for v in range(60)], atol=1e-6)
    assert ours.sum() == pytest.approx(1.0)


def test_static_features_shape_and_scaling():
    gd = GraphData.from_networkx(generate_graph("er", 80, 2))
    f5 = static_node_features(gd, True)
    f4 = static_node_features(gd, False)
    assert f5.shape == (80, 5) and f4.shape == (80, 4) and f5.dtype == np.float32
    assert np.isfinite(f5).all()
    assert f5[:, 0].mean() == pytest.approx(1.0, abs=1e-5)      # degree_rel
    assert f5[:, 1].max() == pytest.approx(1.0, abs=1e-6)       # degree_norm
    assert (f5[:, 3] == 1.0).all()                              # unit node weights
    assert f5[:, 4].mean() == pytest.approx(1.0, abs=1e-5)      # pagerank * n


def test_features_do_not_blow_up_with_size():
    small = static_node_features(GraphData.from_networkx(generate_graph("ba", 50, 1)))
    large = static_node_features(GraphData.from_networkx(generate_graph("ba", 500, 1)))
    assert small[:, 0].mean() == pytest.approx(large[:, 0].mean(), abs=1e-5)


@pytest.mark.parametrize("mode", ["bfs", "degree", "index"])
def test_node_order_is_permutation_and_deterministic(mode):
    gd = GraphData.from_networkx(generate_graph("sbm", 60, 9))
    o1, o2 = compute_node_order(gd, mode), compute_node_order(gd, mode)
    assert sorted(o1.tolist()) == list(range(60)) and (o1 == o2).all()


def test_bfs_order_starts_at_max_degree_and_handles_components():
    G = nx.star_graph(5)                      # centre 0, leaves 1..5
    G.add_edge(10, 11)                        # second component
    order = compute_node_order(GraphData.from_networkx(G), "bfs")
    # GraphData relabels nodes to 0..n-1 in sorted order: labels 10, 11 become indices 6, 7
    assert order[0] == 0 and sorted(order.tolist()) == list(range(8))
    assert set(order[:6].tolist()) == {0, 1, 2, 3, 4, 5}  # finishes component 1 before component 2


def test_degree_order_descending():
    gd = GraphData.from_networkx(generate_graph("ba", 50, 2))
    s = gd.strength[compute_node_order(gd, "degree")]
    assert (np.diff(s) <= 0).all()


def test_graph_data_neighbour_lists_sorted_and_symmetric():
    gd = GraphData.from_networkx(generate_graph("er", 40, 6))
    for v in range(gd.n):
        assert (np.diff(gd.nbrs[v]) > 0).all()
        for u in gd.nbrs[v]:
            assert v in gd.nbrs[u]
    assert gd.edge_index().shape == (2, 2 * gd.m)
