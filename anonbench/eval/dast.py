"""DAST speaker-verification attacker as an evaluation scorer (SECS-DAST).

DAST (Paper 1: "DAST: A Dual-Stream Voice Anonymization Attacker with Staged
Training", arXiv:2603.12840; https://github.com/monkeyDarefeen/DAST) is the
attacker ASV model of the Voice Privacy Challenge 2026: an ECAPA-TDNN over
fbank, gated by a parallel stream over WavLM-Large layers, 192-d embeddings.

Used only for metrics; the StarVC model never sees it. The embedding follows
upstream ``inference/dast_inference.py`` exactly: fbank on the zero-trimmed
waveform with sentence mean normalization, WavLM on the untrimmed waveform
(layer-normed), output L2-normalized.

Weights are downloaded into ``$TORCH_HOME/hub/checkpoints`` on first use.
Override with local files via ``DAST_CKPT_PATH`` / ``DAST_WAVLM_PATH`` (or the
``ckpt_path`` / ``wavlm_path`` arguments).
"""

from __future__ import annotations

import os

import numpy as np
import torch

_DAST_COMMIT = "3047f713edcf7a973c198d62a98aa61dac3c5a13"
_DAST_URL = "https://media.githubusercontent.com/media/monkeyDarefeen/DAST/{commit}/{file}"

# Paper 1 ships two Stage II checkpoints (epochs 2 and 4 of the same run).
PRESETS = {
    "paper1_epoch4": "pretrained_ckpt/epoch_4.ckpt",
    "paper1_epoch2": "pretrained_ckpt/epoch_2.ckpt",
}
DEFAULT_PRESET = "paper1_epoch4"

# Original-format WavLM-Large ({"cfg", "model"}). The Azure link in Microsoft's
# unilm README no longer authenticates; s3prl mirrors the same file on the Hub.
_WAVLM_URL = "https://huggingface.co/s3prl/converted_ckpts/resolve/8cad0b370e7e35f8d56951d95d2be036ea85510c/wavlm_large.pt"


def _load(path: str | None, url: str, file_name: str):
    if path:
        return torch.load(path, map_location="cpu", weights_only=True)
    return torch.hub.load_state_dict_from_url(url, map_location="cpu", weights_only=True, file_name=file_name)


class DASTScorer:
    SAMPLE_RATE = 16000
    output_dim = 192

    def __init__(
        self,
        device: str = "cpu",
        preset: str = DEFAULT_PRESET,
        ckpt_path: str | None = None,
        wavlm_path: str | None = None,
    ):
        from speechbrain.lobes.features import Fbank
        from speechbrain.processing.features import InputNormalization

        from anonbench.eval.third_party.dast.ecapa import DualStreamECAPA
        from anonbench.eval.third_party.dast.wavlm import WavLM, WavLMConfig

        if preset not in PRESETS:
            raise ValueError(f"unknown DAST preset {preset!r}; choose from {sorted(PRESETS)}")
        self.device = device
        self.preset = preset

        state = _load(
            ckpt_path or os.environ.get("DAST_CKPT_PATH"),
            _DAST_URL.format(commit=_DAST_COMMIT, file=PRESETS[preset]),
            f"dast_{preset}.ckpt",
        )
        state = state.get("state_dict", state)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.model = DualStreamECAPA()
        self.model.load_state_dict(state, strict=True)

        w = _load(wavlm_path or os.environ.get("DAST_WAVLM_PATH"), _WAVLM_URL, "dast_wavlm_large.pt")
        self.wavlm_cfg = WavLMConfig(w["cfg"])
        self.wavlm = WavLM(self.wavlm_cfg)
        self.wavlm.load_state_dict(w["model"])

        self.fbank = Fbank(n_mels=80, left_frames=0, right_frames=0, deltas=False)
        self.norm = InputNormalization(norm_type="sentence", std_norm=False)
        for m in (self.model, self.wavlm, self.fbank, self.norm):
            m.to(device).eval()

    @torch.no_grad()
    def embed(self, wav: np.ndarray | torch.Tensor, sr: int) -> np.ndarray:
        """Mono waveform (N,) at ``sr`` -> L2-normalized (192,) float32 embedding."""
        import torch.nn.functional as F
        import torchaudio.functional as AF

        x = torch.as_tensor(wav, dtype=torch.float32).reshape(-1)
        if sr != self.SAMPLE_RATE:
            x = AF.resample(x, sr, self.SAMPLE_RATE)
        x = x.to(self.device)

        trimmed = torch.from_numpy(np.trim_zeros(x.cpu().numpy())).to(self.device)[None]
        fb = self.norm(self.fbank(trimmed), torch.ones(1, device=self.device))

        ssl_in = F.layer_norm(x, x.shape) if self.wavlm_cfg.normalize else x
        (_, layer_results), _ = self.wavlm.extract_features(
            ssl_in[None], output_layer=self.wavlm_cfg.encoder_layers, ret_layer_results=True
        )
        layers = torch.stack([h for h, _ in layer_results[1:]], dim=0)

        emb = self.model(fb, layers)
        return F.normalize(emb, dim=-1).reshape(-1).float().cpu().numpy()
