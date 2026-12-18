"""Masked categorical distribution: forbidden actions have probability EXACTLY zero."""
from __future__ import annotations

import torch


def masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """log-softmax over the allowed actions only; masked entries are -inf.

    ``mask`` is boolean with the same shape as ``logits`` and at least one True per row
    (guaranteed by ``metrics.feasible_mask``).
    """
    mask = mask.bool()
    if not mask.any(dim=-1).all():
        raise ValueError("every row of the action mask needs at least one allowed action")
    return torch.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)


def masked_entropy(log_probs: torch.Tensor) -> torch.Tensor:
    """Entropy per row, treating 0 * log 0 as 0 (no NaN values or gradients)."""
    finite = torch.where(torch.isfinite(log_probs), log_probs, torch.zeros_like(log_probs))
    return -(log_probs.exp() * finite).sum(dim=-1)
