import numpy as np
import pytest

pytest.importorskip("torch_geometric")

from scripts.make_example_figures import align_colours, main


def test_align_colours_ignores_partition_names():
    a = np.array([0, 0, 1, 1, 2])
    np.testing.assert_array_equal(align_colours(np.array([2, 2, 0, 0, 1]), a, 3), a)


def test_baselines_only_run_and_missing_checkpoints_are_skipped(tmp_path):
    main(["--n", "30", "--methods", "greedy", "kl", "gnn_ppo", "--checkpoint-dir", str(tmp_path / "none"),
          "--out-dir", str(tmp_path)])
    assert (tmp_path / "example_sbm_n30_k2_idx0.png").exists()
    assert not list(tmp_path.glob("steps_*.png"))      # no checkpoint -> no step figure


def test_smoke_draws_both_figures(tmp_path):
    main(["--smoke", "--n", "30", "--k", "4", "--methods", "kl", "mlp_ppo", "--steps-method", "mlp_ppo",
          "--out-dir", str(tmp_path)])
    assert (tmp_path / "example_sbm_n30_k4_idx0.png").exists()
    assert (tmp_path / "steps_mlp_ppo_sbm_n30_k4_idx0.png").exists()
