import io
import tarfile

import numpy as np
import pytest
import soundfile as sf
import torch

from starvc.data.dataset import StarVCDataset, collate
from starvc.data.extract import extract
from starvc.data.pack import pack_libritts
from starvc.data.packed import PackedCorpus, cache_name

SR = 24000


def _add(tar, name, data: bytes):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


@pytest.fixture
def libritts_tar(tmp_path):
    """Synthetic LibriTTS-R layout: 2 speakers x 2 utterances, plus one too long."""
    rng = np.random.default_rng(0)
    path = tmp_path / "train_clean_toy.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for spk in ("11", "22"):
            for k, sec in enumerate((1.0, 0.7)):
                uid = f"{spk}_100_000000_00000{k}"
                d = f"LibriTTS_R/train-clean-toy/{spk}/100/"
                buf = io.BytesIO()
                sf.write(buf, rng.standard_normal(int(sec * SR)).astype("float32") * 0.1, SR, format="WAV")
                _add(tar, d + uid + ".normalized.txt", f"utterance {spk} {k}".encode())
                _add(tar, d + uid + ".wav", buf.getvalue())
                _add(tar, d + uid + ".original.txt", b"ignored")
        buf = io.BytesIO()
        sf.write(buf, np.zeros(int(3 * SR), dtype="float32"), SR, format="WAV")
        _add(tar, "LibriTTS_R/x/33/1/33_1_0_0.wav", buf.getvalue())
        _add(tar, "LibriTTS_R/x/33/1/33_1_0_0.normalized.txt", b"too long")
    return path


def test_pack_extract_dataset_model(libritts_tar, tmp_path, cfg, model):
    stats = pack_libritts(libritts_tar, tmp_path / "pack", max_seconds=2.0)
    assert stats["kept"] == 4 and stats["too_long"] == 1

    corpus = PackedCorpus(tmp_path / "pack")
    assert corpus.rows[0]["text"] == "utterance 11 0"
    assert corpus.audio(1).shape == (int(0.7 * SR),)
    # FLAC is PCM_16, so audio round-trips to within quantization error.
    assert np.abs(corpus.audio(0)).max() > 0

    for role in ("codec", "speaker_encoder"):
        extract(corpus, role, getattr(cfg, role), "cpu", batch_seconds=1.5)
    codes = corpus.features(cache_name("codec", cfg.codec))
    assert len(codes) == 4 and codes[0].shape == (int(np.ceil(SR / model.codec.hop_length)), 4)

    ds = StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer, asr_prob=0.5, seed=1)
    batch = collate([ds[i] for i in range(4)])
    assert len(batch["tasks"]) == 4 and batch["source_wav"].shape[0] == 4
    out = model(batch)
    assert torch.isfinite(out["loss"])


def test_missing_cache_is_reported(libritts_tar, tmp_path, cfg, model):
    pack_libritts(libritts_tar, tmp_path / "pack", max_seconds=2.0)
    with pytest.raises(FileNotFoundError, match="starvc.data.extract"):
        StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer)


def test_vc_reference_is_other_utterance(libritts_tar, tmp_path, cfg, model):
    pack_libritts(libritts_tar, tmp_path / "pack", max_seconds=2.0)
    corpus = PackedCorpus(tmp_path / "pack")
    extract(corpus, "codec", cfg.codec, "cpu")
    extract(corpus, "speaker_encoder", cfg.speaker_encoder, "cpu")
    ds = StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer)
    spk = corpus.features(cache_name("speaker_encoder", cfg.speaker_encoder))
    # Speaker 11 has utterances 0 and 1: item 0's reference must be utterance 1.
    assert torch.allclose(ds[0]["speaker_emb"], torch.from_numpy(spk[1][0].astype(np.float32)))


class _FlipConverter:
    """Stand-in for OpenVoice: 'converted' audio is the reversed source at half gain."""

    sample_rate = SR

    def embed(self, wavs):
        return torch.stack([w.std() for w in wavs]).mean()[None]

    def convert(self, wav, src, tgt):
        return wav.flip(0) * 0.5


def test_parallel_shards_feed_dataset(libritts_tar, tmp_path, cfg, model):
    from starvc.data.parallel import build_parallel_shard

    pack_libritts(libritts_tar, tmp_path / "pack", max_seconds=2.0)
    corpus = PackedCorpus(tmp_path / "pack")
    extract(corpus, "codec", cfg.codec, "cpu")
    extract(corpus, "speaker_encoder", cfg.speaker_encoder, "cpu")
    for shard in range(2):
        build_parallel_shard(corpus, _FlipConverter(), tmp_path / "par" / f"shard-{shard:02d}-of-02", shard, 2, log=lambda m: None)

    shards = [PackedCorpus(tmp_path / "par" / f"shard-{s:02d}-of-02") for s in range(2)]
    rows = {r["id"]: (c, i) for c in shards for i, r in enumerate(c.rows)}
    assert sorted(rows) == sorted(r["id"] for r in corpus.rows)
    for c, i in rows.values():
        assert c.rows[i]["voice"] != c.rows[i]["speaker"]

    pattern = str(tmp_path / "par" / "shard-*")
    ds = StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer, parallel_packs=[pattern], parallel_prob=1.0)
    assert ds.parallel_coverage == 1.0
    codes = corpus.features(cache_name("codec", cfg.codec))
    for k in range(len(ds)):
        item = ds[k]
        real = corpus.audio(k)
        assert item["parallel"] and item["task"] == "vc"
        np.testing.assert_allclose(item["wav"].numpy(), real[::-1] * 0.5, atol=1e-4)
        # The target stays the real utterance.
        assert torch.equal(item["codes"], torch.from_numpy(codes[k].astype(np.int64)).T)
    batch = collate([ds[i] for i in range(4)])
    assert batch["parallel"].all() and torch.isfinite(model(batch)["loss"])

    ds0 = StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer, parallel_packs=[pattern], parallel_prob=0.0)
    assert not any(ds0[k]["parallel"] for k in range(len(ds0)))
    with pytest.raises(ValueError, match="no parallel audio"):
        StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer, parallel_prob=0.5)


def test_parallel_target_side(libritts_tar, tmp_path, cfg, model):
    """Paper direction: real source, OpenVoice copy as target, reference = another copy in the same voice."""
    from starvc.data.parallel import build_parallel_shard

    pack_libritts(libritts_tar, tmp_path / "pack", max_seconds=2.0)
    corpus = PackedCorpus(tmp_path / "pack")
    for role in ("codec", "speaker_encoder"):
        extract(corpus, role, getattr(cfg, role), "cpu")
    build_parallel_shard(corpus, _FlipConverter(), tmp_path / "par" / "shard-00-of-01", log=lambda m: None)
    par = PackedCorpus(tmp_path / "par" / "shard-00-of-01")
    pattern = str(tmp_path / "par" / "shard-*")
    with pytest.raises(FileNotFoundError, match="parallel packs"):
        StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer, parallel_packs=[pattern], parallel_prob=1.0, parallel_side="target")
    for role in ("codec", "speaker_encoder"):
        extract(par, role, getattr(cfg, role), "cpu")

    ds = StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer, parallel_packs=[pattern], parallel_prob=1.0, parallel_side="target")
    pcodes = par.features(cache_name("codec", cfg.codec))
    pspk = par.features(cache_name("speaker_encoder", cfg.speaker_encoder))
    pid = {r["id"]: i for i, r in enumerate(par.rows)}
    for k in range(len(ds)):
        item = ds[k]
        pri = pid[corpus.rows[k]["id"]]
        assert item["parallel"]
        # Source is the real audio, target codes are the copy's.
        np.testing.assert_allclose(item["wav"].numpy(), corpus.audio(k), atol=1e-6)
        assert torch.equal(item["codes"], torch.from_numpy(pcodes[pri].astype(np.int64)).T)
        # Reference: a copy in the same voice (another one when available).
        voice = par.rows[pri]["voice"]
        same_voice = [i for i, r in enumerate(par.rows) if r["voice"] == voice]
        refs = [i for i in same_voice if i != pri] or [pri]
        assert any(torch.allclose(item["speaker_emb"], torch.from_numpy(pspk[i][0].astype(np.float32))) for i in refs)
    assert torch.isfinite(model(collate([ds[i] for i in range(4)]))["loss"])
    with pytest.raises(ValueError, match="parallel_side"):
        StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer, parallel_side="both")


def test_perturb_keeps_length_and_changes_pitch():
    import random

    from starvc.data.perturb import perturb

    t = np.arange(SR) / SR
    wav = (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)  # voiced: 150 Hz tone
    out = perturb(wav, SR, random.Random(0))
    assert out.shape == wav.shape and out.dtype == np.float32
    assert np.abs(out).max() <= 1.0 and not np.allclose(out, wav, atol=1e-3)
    noise = np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1  # no pitch: formants only
    assert perturb(noise, SR, random.Random(1)).shape == noise.shape


def test_dataset_perturbs_vc_sources_only(libritts_tar, tmp_path, cfg, model):
    pack_libritts(libritts_tar, tmp_path / "pack", max_seconds=2.0)
    corpus = PackedCorpus(tmp_path / "pack")
    for role in ("codec", "speaker_encoder"):
        extract(corpus, role, getattr(cfg, role), "cpu")
    ds = StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer, perturb_prob=1.0, same_utterance_ref=True)
    spk = corpus.features(cache_name("speaker_encoder", cfg.speaker_encoder))
    for k in range(len(ds)):
        item = ds[k]
        assert item["perturbed"] and item["wav"].shape[0] == len(corpus.audio(k))
        assert torch.allclose(item["speaker_emb"], torch.from_numpy(spk[k][0].astype(np.float32)))
    asr = StarVCDataset([tmp_path / "pack"], cfg, model.tokenizer, asr_prob=1.0, perturb_prob=1.0)
    assert not any(asr[k]["perturbed"] for k in range(len(asr)))


def test_perturb_falls_back_on_error_or_hang(monkeypatch):
    import random
    import time

    from starvc.data import perturb as P

    wav = (0.3 * np.sin(2 * np.pi * 150 * np.arange(SR) / SR)).astype(np.float32)
    real = P._change_gender

    def hangs_with_pitch(w, sr, formant, median, rng_):
        if median != 0.0:  # pitch change hangs, formant-only works
            time.sleep(60)
        return real(w, sr, formant, median, rng_) * 0 + 0.25

    monkeypatch.setattr(P, "_change_gender", hangs_with_pitch)
    t = time.time()
    out = P.perturb(wav, SR, random.Random(0), timeout=1.0)
    assert time.time() - t < 10 and out.shape == wav.shape and np.allclose(out, 0.25)

    def always_fails(*args):
        raise RuntimeError("praat")

    monkeypatch.setattr(P, "_change_gender", always_fails)
    np.testing.assert_array_equal(P.perturb(wav, SR, random.Random(0), timeout=1.0), wav)
