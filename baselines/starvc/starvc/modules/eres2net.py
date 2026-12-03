"""ERes2Net speaker encoder (paper: ERes2Net-large from 3D-Speaker)."""

from __future__ import annotations

import torch

from starvc.modules.base import SpeakerEncoder
from starvc.registry import register

_MODELSCOPE = "https://www.modelscope.cn/models/{repo}/resolve/master/{file}"

PRESETS = {
    "large_3dspeaker": {
        "repo": "iic/speech_eres2net_large_sv_zh-cn_3dspeaker_16k",
        "file": "eres2net_large_model.ckpt",
        "args": {"feat_dim": 80, "embedding_size": 512, "m_channels": 64},
    },
    # English (VoxCeleb) ERes2Net-base. 3D-Speaker publishes no English large model.
    "base_voxceleb": {
        "repo": "iic/speech_eres2net_sv_en_voxceleb_16k",
        "file": "pretrained_eres2net.ckpt",
        "args": {"feat_dim": 80, "embedding_size": 192, "m_channels": 32},
    },
}


@register("speaker_encoder", "eres2net")
class ERes2NetEncoder(SpeakerEncoder):
    sample_rate = 16000

    def __init__(self, preset: str = "large_3dspeaker", checkpoint_url: str | None = None):
        super().__init__()
        from starvc.modules.third_party.eres2net import ERes2Net

        p = PRESETS[preset]
        self.model = ERes2Net(**p["args"])
        url = checkpoint_url or _MODELSCOPE.format(**p)
        state = torch.hub.load_state_dict_from_url(url, map_location="cpu", weights_only=True, file_name=f"eres2net_{preset}.ckpt")
        self.model.load_state_dict(state)
        self.output_dim = p["args"]["embedding_size"]
        self.n_mels = p["args"]["feat_dim"]

    def forward(self, wav, lengths):
        import torchaudio.compliance.kaldi as kaldi

        # Per utterance: the stats pooling would otherwise include padding.
        embs = []
        for w, n in zip(wav, lengths):
            feat = kaldi.fbank(w[None, : int(n)].float(), num_mel_bins=self.n_mels, sample_frequency=self.sample_rate, dither=0.0)
            feat = feat - feat.mean(0, keepdim=True)
            embs.append(self.model(feat[None].to(next(self.model.parameters()).dtype))[0])
        return torch.stack(embs)
