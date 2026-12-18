"""GAE against a hand-computed example, masked probabilities, clipped loss on toy inputs."""
import math

import numpy as np
import pytest
import torch

from src.models.masked import masked_entropy, masked_log_probs
from src.ppo import compute_gae, ppo_loss


def test_gae_hand_computed():
    r = np.array([[1.0], [2.0], [3.0]])
    v = np.array([[0.5], [1.0], [1.5]])
    adv, ret = compute_gae(r, v, np.zeros_like(r), np.array([2.0]), gamma=1.0, lam=0.5)
    # deltas 1.5, 2.5, 3.5  ->  adv2 = 3.5, adv1 = 2.5 + 0.5*3.5, adv0 = 1.5 + 0.5*4.25
    np.testing.assert_allclose(adv[:, 0], [3.625, 4.25, 3.5])
    np.testing.assert_allclose(ret[:, 0], [4.125, 5.25, 5.0])


def test_gae_does_not_bootstrap_across_episode_end():
    r = np.array([[1.0], [2.0], [3.0]])
    v = np.array([[0.5], [1.0], [1.5]])
    d = np.array([[0.0], [1.0], [0.0]])
    adv, _ = compute_gae(r, v, d, np.array([2.0]), gamma=1.0, lam=0.5)
    np.testing.assert_allclose(adv[:, 0], [2.0, 1.0, 3.5])


def test_masked_probabilities_zero_and_normalised():
    logits = torch.tensor([[5.0, 1.0, 9.0, 0.0], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[True, True, False, True], [False, True, False, False]])
    logp = masked_log_probs(logits, mask)
    p = logp.exp()
    assert torch.all(p[~mask] == 0.0)
    torch.testing.assert_close(p.sum(dim=1), torch.ones(2))
    ent = masked_entropy(logp)
    assert ent[1].item() == 0.0
    ent.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_mask_with_no_allowed_action_is_rejected():
    with pytest.raises(ValueError):
        masked_log_probs(torch.zeros(1, 2), torch.zeros(1, 2, dtype=torch.bool))


@pytest.mark.parametrize("advantage, expected", [(1.0, -1.2), (-1.0, 2.0)])
def test_clipped_policy_loss(advantage, expected):
    # ratio = 2, eps = 0.2
    total, parts = ppo_loss(torch.tensor([math.log(2.0)]), torch.zeros(1), torch.tensor([advantage]),
                            torch.tensor([1.0]), torch.zeros(1), torch.zeros(1), 0.2, 0.0, 0.0)
    assert parts["policy_loss"].item() == pytest.approx(expected)
    assert total.item() == pytest.approx(expected)
    assert parts["value_loss"].item() == pytest.approx(0.5)
    assert parts["clip_fraction"].item() == 1.0
