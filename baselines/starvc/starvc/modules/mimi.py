"""Mimi neural codec (Kyutai), via transformers."""

from __future__ import annotations

import torch

from starvc.modules.base import Codec
from starvc.registry import register


@register("codec", "mimi")
class MimiCodec(Codec):
    sample_rate = 24000
    frame_rate = 12.5

    def __init__(self, model_name: str = "kyutai/mimi", num_codebooks: int = 8):
        super().__init__()
        from transformers import MimiModel

        self.model = MimiModel.from_pretrained(model_name)
        self.num_codebooks = num_codebooks
        self.codebook_size = self.model.config.codebook_size

    def encode(self, wav, lengths):
        mask = (torch.arange(wav.shape[1], device=wav.device)[None] < lengths[:, None]).long()
        out = self.model.encode(wav[:, None].float(), padding_mask=mask[:, None], num_quantizers=self.num_codebooks)
        n = torch.div(lengths + self.hop_length - 1, self.hop_length, rounding_mode="floor")
        return out.audio_codes, n

    def decode(self, codes):
        return self.model.decode(codes).audio_values[:, 0]
