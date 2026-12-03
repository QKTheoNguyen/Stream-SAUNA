"""Trainable adapters between frozen encoders and the LM (paper Fig. 2)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SemanticAdapter(nn.Module):
    """Gated MLP: Linear(SiLU(Linear(x)) * Linear(x)).

    ``stack`` > 1 concatenates that many consecutive frames first, lowering the
    frame rate (1 = paper setting).
    """

    def __init__(self, in_dim: int, dim: int, stack: int = 1):
        super().__init__()
        self.stack = stack
        in_dim = in_dim * stack
        self.gate = nn.Linear(in_dim, dim)
        self.up = nn.Linear(in_dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.stack > 1:
            B, T, D = x.shape
            pad = (-T) % self.stack
            x = F.pad(x, (0, 0, 0, pad))
            x = x.reshape(B, (T + pad) // self.stack, D * self.stack)
            lengths = torch.div(lengths + self.stack - 1, self.stack, rounding_mode="floor")
        return self.out(F.silu(self.gate(x)) * self.up(x)), lengths


class SpeakerAdapter(nn.Module):
    """Linear -> SiLU -> Dropout -> LayerNorm -> Linear. Output (B, Ns, dim)."""

    def __init__(self, in_dim: int, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.net(x)
