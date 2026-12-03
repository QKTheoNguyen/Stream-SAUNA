"""Interfaces for the swappable module roles.

Every implementation declares the sample rate it expects; the model resamples
its input to that rate, so encoders never have to agree with each other.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class SemanticEncoder(nn.Module):
    """Source speech -> frame-level semantic features."""

    sample_rate: int
    frame_rate: float
    output_dim: int
    # True if frame t only depends on audio up to frame t (needed for streaming).
    causal: bool = False

    def forward(
        self, wav: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """wav (B, N) at ``sample_rate`` -> feats (B, T, output_dim), feat lengths (B,)."""
        raise NotImplementedError


class SpeakerEncoder(nn.Module):
    """Target speech -> speaker representation."""

    sample_rate: int
    output_dim: int

    def forward(self, wav: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """wav (B, N) at ``sample_rate`` -> (B, output_dim) or (B, Ns, output_dim)."""
        raise NotImplementedError


class Codec(nn.Module):
    """Waveform <-> multi-codebook discrete tokens."""

    sample_rate: int
    frame_rate: float
    num_codebooks: int
    codebook_size: int

    def encode(
        self, wav: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """wav (B, N) -> codes (B, K, T) long, code lengths (B,)."""
        raise NotImplementedError

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (B, K, T) -> wav (B, N)."""
        raise NotImplementedError

    @property
    def hop_length(self) -> int:
        return round(self.sample_rate / self.frame_rate)


class Backbone(nn.Module):
    """Causal decoder over input embeddings, with its own text embedding/head."""

    dim: int
    text_vocab_size: int

    def embed_text(self, ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def text_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        """inputs_embeds (B, L, dim); attention_mask (B, L_past + L) bool;
        position_ids (B, L). Returns hidden (B, L, dim) and the new cache."""
        raise NotImplementedError


class Tokenizer:
    """Text <-> ids. Must provide EOS and PAD ids inside the backbone's vocab."""

    eos_id: int
    pad_id: int

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError
