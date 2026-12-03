"""Tiny random implementations of every role, for CPU tests and debugging."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from starvc.modules.base import Backbone, Codec, SemanticEncoder, SpeakerEncoder, Tokenizer
from starvc.registry import register


def _frames(wav: torch.Tensor, hop: int) -> torch.Tensor:
    B, N = wav.shape
    T = math.ceil(N / hop)
    return F.pad(wav, (0, T * hop - N)).reshape(B, T, hop)


@register("semantic_encoder", "dummy")
class DummySemanticEncoder(SemanticEncoder):
    def __init__(self, sample_rate: int = 16000, frame_rate: float = 50.0, output_dim: int = 32, causal: bool = True):
        super().__init__()
        self.sample_rate = sample_rate
        self.frame_rate = frame_rate
        self.output_dim = output_dim
        self.causal = causal
        self.hop = round(sample_rate / frame_rate)
        self.proj = nn.Linear(self.hop, output_dim)

    def forward(self, wav, lengths):
        feats = self.proj(_frames(wav, self.hop))
        return feats, torch.div(lengths + self.hop - 1, self.hop, rounding_mode="floor")


@register("speaker_encoder", "dummy")
class DummySpeakerEncoder(SpeakerEncoder):
    def __init__(self, sample_rate: int = 16000, output_dim: int = 16):
        super().__init__()
        self.sample_rate = sample_rate
        self.output_dim = output_dim
        self.hop = 160
        self.proj = nn.Linear(self.hop, output_dim)

    def forward(self, wav, lengths):
        x = self.proj(_frames(wav, self.hop))
        n = torch.div(lengths + self.hop - 1, self.hop, rounding_mode="floor")
        valid = torch.arange(x.shape[1], device=x.device)[None] < n[:, None]
        return (x * valid[..., None]).sum(1) / n.clamp(min=1)[:, None]


@register("codec", "dummy")
class DummyCodec(Codec):
    """Codes are quantized frame statistics; decode emits sines. Shapes only."""

    def __init__(self, sample_rate: int = 24000, frame_rate: float = 12.5, num_codebooks: int = 4, codebook_size: int = 16):
        super().__init__()
        self.sample_rate = sample_rate
        self.frame_rate = frame_rate
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.register_buffer("proj", torch.randn(self.hop_length, num_codebooks), persistent=False)

    def encode(self, wav, lengths):
        x = _frames(wav, self.hop_length) @ self.proj  # (B, T, K)
        codes = (torch.sigmoid(x) * self.codebook_size).long().clamp(max=self.codebook_size - 1)
        n = torch.div(lengths + self.hop_length - 1, self.hop_length, rounding_mode="floor")
        return codes.transpose(1, 2), n

    def decode(self, codes):
        B, K, T = codes.shape
        t = torch.arange(T * self.hop_length, device=codes.device) / self.sample_rate
        f0 = 100.0 + 20.0 * codes[:, 0].float().repeat_interleave(self.hop_length, dim=1)
        return 0.1 * torch.sin(2 * math.pi * f0 * t)


@register("tokenizer", "dummy")
class DummyTokenizer(Tokenizer):
    """Byte-level: ids 0..255, then EOS and PAD."""

    vocab_size = 258
    eos_id = 256
    pad_id = 257

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.o = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, attn_mask, past):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.o(a.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x)), (k, v)


@register("backbone", "dummy")
class DummyBackbone(Backbone):
    def __init__(self, dim: int = 32, layers: int = 2, heads: int = 4, text_vocab_size: int = 258, max_positions: int = 4096):
        super().__init__()
        self.dim = dim
        self.text_vocab_size = text_vocab_size
        self.tok = nn.Embedding(text_vocab_size, dim)
        self.pos = nn.Embedding(max_positions, dim)
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(dim)

    def embed_text(self, ids):
        return self.tok(ids)

    def text_logits(self, hidden):
        return hidden @ self.tok.weight.T

    def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values=None, use_cache=False):
        B, L, _ = inputs_embeds.shape
        Lk = attention_mask.shape[1]
        q_idx = torch.arange(Lk - L, Lk, device=inputs_embeds.device)[:, None]
        k_idx = torch.arange(Lk, device=inputs_embeds.device)[None]
        # Each query also sees itself so padded rows never get an all-masked softmax.
        mask = (k_idx <= q_idx) & (attention_mask[:, None, :].bool() | (k_idx == q_idx))
        mask = mask[:, None]  # (B, 1, L, Lk)
        x = inputs_embeds + self.pos(position_ids)
        new_past: list[Any] = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, mask, None if past_key_values is None else past_key_values[i])
            new_past.append(kv)
        return self.ln(x), (new_past if use_cache else None)
