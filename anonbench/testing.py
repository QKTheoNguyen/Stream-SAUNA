"""Synthetic corpora for tests (shared by the anonbench and baseline test suites)."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np

LIBRITTS_SR = 24000


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def make_libritts_tar(path: str | Path) -> Path:
    """Synthetic LibriTTS-R layout: 2 speakers x 2 utterances (1.0 s, 0.7 s), plus one too long (3 s)."""
    import soundfile as sf

    rng = np.random.default_rng(0)
    path = Path(path)
    with tarfile.open(path, "w:gz") as tar:
        for spk in ("11", "22"):
            for k, sec in enumerate((1.0, 0.7)):
                uid = f"{spk}_100_000000_00000{k}"
                d = f"LibriTTS_R/train-clean-toy/{spk}/100/"
                buf = io.BytesIO()
                sf.write(buf, rng.standard_normal(int(sec * LIBRITTS_SR)).astype("float32") * 0.1, LIBRITTS_SR, format="WAV")
                _add(tar, d + uid + ".normalized.txt", f"utterance {spk} {k}".encode())
                _add(tar, d + uid + ".wav", buf.getvalue())
                _add(tar, d + uid + ".original.txt", b"ignored")
        buf = io.BytesIO()
        sf.write(buf, np.zeros(int(3 * LIBRITTS_SR), dtype="float32"), LIBRITTS_SR, format="WAV")
        _add(tar, "LibriTTS_R/x/33/1/33_1_0_0.wav", buf.getvalue())
        _add(tar, "LibriTTS_R/x/33/1/33_1_0_0.normalized.txt", b"too long")
    return path
