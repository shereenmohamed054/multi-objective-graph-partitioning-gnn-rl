import numpy as np
import pytest

from src.graph_data import GraphData
from src.metrics import (capacity, count_violations, cut_ratio, edge_cut_weight,
                         evaluate_partition, imbalance, partition_loads)
from tests.helpers import path_graph


def test_capacity_values_and_float_noise():
    assert capacity(50, 2, 0.1) == 28          # 27.5 -> 28
    assert capacity(100, 4, 0.0) == 25
    assert capacity(30, 3, 0.1) == 11          # 1.1*30/3 = 11.000000000000002 must NOT become 12


def test_cut_and_ratio_on_path():
    gd = GraphData.from_networkx(path_graph(4))
    a = np.array([0, 0, 1, 1])
    assert edge_cut_weight(gd, a) == 1.0
    assert cut_ratio(gd, a) == pytest.approx(1 / 3)
    assert edge_cut_weight(gd, np.array([0, 1, 0, 1])) == 3.0


def test_weighted_cut():
    G = path_graph(3)
    G[0][1]["weight"] = 5.0
    gd = GraphData.from_networkx(G)
    assert edge_cut_weight(gd, np.array([0, 1, 1])) == 5.0
    assert cut_ratio(gd, np.array([0, 1, 1])) == pytest.approx(5 / 6)


def test_partial_assignment_ignores_unassigned():
    gd = GraphData.from_networkx(path_graph(4))
    assert edge_cut_weight(gd, np.array([0, -1, 1, -1])) == 0.0
    assert partition_loads(gd.node_weight, np.array([0, -1, 1, 1]), 2).tolist() == [1.0, 2.0]


def test_imbalance_and_violations():
    loads = np.array([3.0, 1.0])
    assert imbalance(loads, 4.0, 2) == pytest.approx(0.5)
    assert imbalance(np.array([2.0, 2.0]), 4.0, 2) == 0.0
    assert count_violations(loads, 2.0) == (1, 1.0)
    assert count_violations(loads, 3.0) == (0, 0.0)


def test_evaluate_partition_dict_and_validation():
    G = path_graph(4)
    res = evaluate_partition(G, [0, 0, 1, 1], k=2, epsilon=0.0)
    assert res["cut"] == 1.0 and res["imbalance"] == 0.0 and res["feasible"]
    bad = evaluate_partition(G, [0, 0, 0, 1], k=2, epsilon=0.0)
    assert bad["violations"] == 1 and not bad["feasible"] and bad["imbalance"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        evaluate_partition(G, [0, 0, 1, -1], k=2, epsilon=0.0)
    with pytest.raises(ValueError):
        evaluate_partition(G, [0, 0, 1], k=2, epsilon=0.0)
