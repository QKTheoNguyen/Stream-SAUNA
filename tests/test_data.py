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
