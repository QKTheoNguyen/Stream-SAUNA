"""Inode-friendly corpus storage: a handful of large files per split.

Layout of a pack directory::

    meta.json                 sample_rate, num_utterances, source
    index.jsonl               one row per utterance (id, speaker, text, byte offsets)
    audio.bin                 concatenated FLAC files
    features/<cache_name>/    cached frozen-module outputs
        data.bin              concatenated (T_i, *shape) arrays, raw
        offsets.npy           (N + 1,) row offsets into data.bin
        meta.json             dtype, shape, module spec
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def cache_name(role: str, spec: dict[str, Any]) -> str:
    """Stable directory name for the outputs of one module configuration."""
    digest = hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]
    return f"{role}-{spec['name']}-{digest}"


class PackedCorpus:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        self.sample_rate: int = self.meta["sample_rate"]
        with open(self.root / "index.jsonl") as f:
            self.rows: list[dict[str, Any]] = [json.loads(line) for line in f]
        self._fd: int | None = None
        self._pid: int | None = None
        self._features: dict[str, FeatureStore] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _file(self) -> int:
        # One descriptor per process, so DataLoader workers do not share offsets.
        if self._fd is None or self._pid != os.getpid():
            self._fd = os.open(self.root / "audio.bin", os.O_RDONLY)
            self._pid = os.getpid()
        return self._fd

    def audio(self, i: int) -> np.ndarray:
        import soundfile as sf

        row = self.rows[i]
        data = os.pread(self._file(), row["nbytes"], row["offset"])
        wav, sr = sf.read(io.BytesIO(data), dtype="float32")
        assert sr == self.sample_rate
        return wav

    def features(self, name: str) -> "FeatureStore":
        if name not in self._features:
            self._features[name] = FeatureStore(self.root / "features" / name)
        return self._features[name]

    def has_features(self, name: str) -> bool:
        return (self.root / "features" / name / "offsets.npy").exists()

    def __getstate__(self):
        # Descriptors and memmaps are reopened lazily in each worker.
        state = dict(self.__dict__)
        state["_fd"] = None
        state["_features"] = {}
        return state


class FeatureStore:
    def __init__(self, root: Path):
        self.meta = json.loads((root / "meta.json").read_text())
        self.offsets = np.load(root / "offsets.npy")
        shape = tuple(self.meta["shape"])
        self.data = np.memmap(root / "data.bin", dtype=self.meta["dtype"], mode="r").reshape(-1, *shape)

    def __getitem__(self, i: int) -> np.ndarray:
        return np.asarray(self.data[self.offsets[i] : self.offsets[i + 1]])

    def __len__(self) -> int:
        return len(self.offsets) - 1


def write_features(root: Path, arrays: list[np.ndarray], dtype: str, spec: dict[str, Any]) -> None:
    """Write per-utterance arrays (T_i, *shape), in index order, atomically."""
    root.mkdir(parents=True, exist_ok=True)
    shape = list(arrays[0].shape[1:])
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    tmp = root / "data.bin.tmp"
    with open(tmp, "wb") as f:
        for i, a in enumerate(arrays):
            assert list(a.shape[1:]) == shape
            f.write(np.ascontiguousarray(a, dtype=dtype).tobytes())
            offsets[i + 1] = offsets[i] + a.shape[0]
    tmp.rename(root / "data.bin")
    (root / "meta.json").write_text(json.dumps({"dtype": dtype, "shape": shape, "spec": spec}, indent=1))
    np.save(root / "offsets.npy", offsets)  # written last: marks the cache complete
