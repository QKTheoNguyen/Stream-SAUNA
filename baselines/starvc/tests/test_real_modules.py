"""Integration tests with the real pretrained modules.

Slow and needs downloads; run with ``STARVC_SLOW=1 pytest tests/test_real_modules.py``
(ideally on a GPU node). Audio comes from ``STARVC_TEST_AUDIO``, a directory of
LibriSpeech-style ``<spk>/<chapter>/*.flac`` files.
"""

import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("STARVC_SLOW") != "1" or "STARVC_TEST_AUDIO" not in os.environ,
    reason="set STARVC_SLOW=1 and STARVC_TEST_AUDIO",
)

AUDIO_DIR = Path(os.environ.get("STARVC_TEST_AUDIO", "."))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _load(path, sr):
    import soundfile as sf
    import torchaudio

    wav, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torchaudio.functional.resample(torch.from_numpy(wav).mean(1), file_sr, sr)


@pytest.fixture(scope="module")
def utts():
    """Two utterances from speaker A and one from speaker B."""
    speakers = sorted(p for p in AUDIO_DIR.iterdir() if p.is_dir())[:2]
    files = [sorted(next(s.iterdir()).glob("*.flac")) for s in speakers]
    return files[0][0], files[0][1], files[1][0]


def test_whisper_matches_hf_on_30s_input(utts):
    from transformers import WhisperFeatureExtractor, WhisperModel

    from starvc import build

    enc = build("semantic_encoder", {"name": "whisper"}).to(DEVICE).eval()
    wav = _load(utts[0], 16000)[: 16000 * 30]
    wav = torch.nn.functional.pad(wav, (0, 16000 * 30 - wav.numel()))
    with torch.no_grad():
        ours, lens = enc(wav[None].to(DEVICE), torch.tensor([wav.numel()], device=DEVICE))
        fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
        feats = fe(wav.numpy(), sampling_rate=16000, return_tensors="pt").input_features.to(DEVICE)
        ref = WhisperModel.from_pretrained("openai/whisper-small").get_encoder().to(DEVICE)(feats).last_hidden_state
    assert ours.shape == ref.shape == (1, 1500, 768)
    assert int(lens[0]) == 1500
    assert (ours - ref).abs().max() < 1e-2


def test_eres2net_separates_speakers(utts):
    from starvc import build

    enc = build("speaker_encoder", {"name": "eres2net"}).to(DEVICE).eval()
    wavs = [_load(u, 16000) for u in utts]
    lens = torch.tensor([w.numel() for w in wavs], device=DEVICE)
    batch = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True).to(DEVICE)
    with torch.no_grad():
        e = torch.nn.functional.normalize(enc(batch, lens), dim=-1)
        alone = enc(batch[:1, : lens[0]], lens[:1])
    assert e.shape == (3, 512)
    same, diff = (e[0] @ e[1]).item(), (e[0] @ e[2]).item()
    assert same > diff, (same, diff)
    # Batch padding must not change the embedding.
    assert torch.allclose(torch.nn.functional.normalize(alone, dim=-1)[0], e[0], atol=1e-4)


def test_dast_separates_speakers(utts):
    import numpy as np

    from anonbench.eval.dast import DASTScorer

    scorer = DASTScorer(DEVICE)
    # Native 16 kHz and resampled 24 kHz input must agree.
    e = [scorer.embed(_load(u, 16000).numpy(), 16000) for u in utts]
    e24 = scorer.embed(_load(utts[0], 24000).numpy(), 24000)
    assert all(x.shape == (192,) and abs(np.linalg.norm(x) - 1) < 1e-4 for x in e)
    same, diff = float(e[0] @ e[1]), float(e[0] @ e[2])
    assert same > diff, (same, diff)
    assert float(e[0] @ e24) > 0.98


def test_mimi_roundtrip(utts):
    from starvc import build

    codec = build("codec", {"name": "mimi", "num_codebooks": 8}).to(DEVICE).eval()
    wav = _load(utts[0], 24000)[: 24000 * 4][None].to(DEVICE)
    with torch.no_grad():
        codes, n = codec.encode(wav, torch.tensor([wav.shape[1]], device=DEVICE))
        out = codec.decode(codes)
    assert codes.shape == (1, 8, 50) and int(n[0]) == 50
    assert int(codes.max()) < codec.codebook_size == 2048
    assert out.shape[1] == 50 * 1920


def test_full_model_loss_and_generate(utts):
    from starvc.config import ModelConfig, SamplingConfig
    from starvc.model import StarVCModel

    cfg = ModelConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "starvc.yaml")
    model = StarVCModel(cfg).to(DEVICE)
    sr = cfg.sample_rate
    wavs = [_load(u, sr)[: sr * 5] for u in utts[:2]]
    lens = torch.tensor([w.numel() for w in wavs], device=DEVICE)
    wav = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True).to(DEVICE)
    with torch.no_grad():
        codes, code_lens = model.codec.encode(wav, lens)
    text = [torch.tensor(model.tokenizer.encode(t)) for t in ["hello world", "a test"]]
    batch = {
        "tasks": ["vc", "asr"], "source_wav": wav, "source_lens": lens,
        "target_wav": wav.flip(0), "target_lens": lens.flip(0), "text_ids": text,
        "codes": [codes[0, :, : code_lens[0]], None],
    }
    model.set_trainable(["semantic_adapter", "speaker_adapter", "lm"])
    out = model(batch)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.backbone.lm.model.layers[0].self_attn.q_proj.weight.grad is not None

    model.eval()
    with torch.no_grad():
        prefixes = model._conditions(batch)
        greedy = SamplingConfig(text_temperature=0, audio_temperature=0, max_steps=12)
        together = model.generate(prefixes, ["vc", "vc"], greedy)
        alone = model.generate(prefixes[1:], ["vc"], greedy)
    assert together[0]["codes"].shape[0] == 8
    # Left padding through the HF cache path must not change the result.
    assert torch.equal(alone[0]["codes"], together[1]["codes"])
