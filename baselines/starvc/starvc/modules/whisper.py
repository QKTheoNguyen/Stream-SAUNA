"""Whisper encoder as semantic encoder (paper: Whisper-small)."""

from __future__ import annotations

import inspect

import torch
from torch.nn import functional as F

from starvc.modules.base import SemanticEncoder
from starvc.registry import register

N_FFT, HOP = 400, 160


@register("semantic_encoder", "whisper")
class WhisperEncoder(SemanticEncoder):
    """Runs on the real length instead of padding to 30 s: positional
    embeddings are sliced, and log-mel normalization uses each utterance's
    own valid frames.

    Note: utterances in a batch attend over the zero-padded tail of shorter
    ones, as vanilla Whisper attends over its 30 s padding.
    """

    sample_rate = 16000
    frame_rate = 50.0
    causal = False

    def __init__(self, model_name: str = "openai/whisper-small"):
        super().__init__()
        from transformers import WhisperFeatureExtractor, WhisperModel

        self.encoder = WhisperModel.from_pretrained(model_name).get_encoder()
        fe = WhisperFeatureExtractor.from_pretrained(model_name)
        self.register_buffer("mel_filters", torch.tensor(fe.mel_filters, dtype=torch.float32), persistent=False)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self.output_dim = self.encoder.config.d_model
        self.max_frames = self.encoder.config.max_source_positions
        # layer_head_mask was dropped from the layer signature in newer transformers.
        params = inspect.signature(self.encoder.layers[0].forward).parameters
        self._layer_kwargs = {"attention_mask": None}
        if "layer_head_mask" in params:
            self._layer_kwargs["layer_head_mask"] = None

    def log_mel(self, wav: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stft = torch.stft(wav.float(), N_FFT, HOP, window=self.window, return_complex=True)
        power = stft[..., :-1].abs() ** 2
        mel = self.mel_filters.T @ power  # (B, n_mels, frames)
        logmel = mel.clamp(min=1e-10).log10()
        n = torch.div(lengths, HOP, rounding_mode="floor").clamp(min=1)
        valid = torch.arange(logmel.shape[-1], device=wav.device)[None] < n[:, None]
        peak = logmel.masked_fill(~valid[:, None], float("-inf")).amax(dim=(1, 2), keepdim=True)
        logmel = torch.maximum(logmel, peak - 8.0)
        return (logmel + 4.0) / 4.0, n

    def forward(self, wav, lengths):
        mel, n = self.log_mel(wav, lengths)
        enc = self.encoder
        x = F.gelu(enc.conv1(mel.to(enc.conv1.weight.dtype)))
        x = F.gelu(enc.conv2(x)).transpose(1, 2)
        T = x.shape[1]
        if T > self.max_frames:
            raise ValueError(f"Input longer than {self.max_frames / self.frame_rate:.0f} s")
        x = x + enc.embed_positions.weight[:T]
        for layer in enc.layers:
            out = layer(x, **self._layer_kwargs)
            x = out[0] if isinstance(out, tuple) else out
        x = enc.layer_norm(x)
        # conv2: kernel 3, stride 2, padding 1
        feat_lens = torch.div(n - 1, 2, rounding_mode="floor") + 1
        return x, feat_lens
