"""Temporal attention over LSTM hidden states.

Learns which frames in a window matter (hard-brake onset, occlusion burst,
steering spike) instead of treating every timestep equally. The weights are
returned so a reviewer can see *where* in the clip the model looked.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    """Additive (Bahdanau-style) attention pooling with optional multiple heads."""

    def __init__(self, hidden_dim: int, heads: int = 1) -> None:
        super().__init__()
        self.heads = heads
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, heads, bias=False)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """seq: (B, T, D) -> context (B, D), weights (B, T) summing to 1 over T."""
        logits = self.score(torch.tanh(self.proj(seq)))  # (B, T, heads)
        weights = torch.softmax(logits, dim=1).mean(dim=-1)  # (B, T)
        context = torch.einsum("bt,btd->bd", weights, seq)
        return context, weights
