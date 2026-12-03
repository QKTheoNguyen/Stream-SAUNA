"""Metric plugins for anonbench.eval.score.

Each plugin is a function ``(ctx: Context) -> dict[row, dict[column, value]]``
where row is "source" (the unconverted audio) or a run's system name. Plugins
load their model once, then go over the source audio and every run.

Per-utterance model outputs (embeddings, transcripts, emotion scores) are
cached, so re-scoring after adding a run or a metric only computes what is new:

  source side   <trials dir>/cache/<protocol>/<key>.npz
  each run      <run dir>/cache/<key>.npz
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from anonbench.eval.trials import TrialAudio

MIN_SECONDS = 0.5  # shorter outputs (the model may stop at once) get a fallback value, not a model call


@dataclass
class Run:
    name: str
    dir: Path
    meta: dict[str, Any]
    rows: dict[str, dict[str, Any]]

    @property
    def sample_rate(self) -> int:
        return self.meta["sample_rate"]

    def wav(self, item: dict[str, Any]) -> np.ndarray:
        import soundfile as sf

        row = self.rows[item["id"]]
        wav, sr = sf.read(self.dir / row["wav"], dtype="float32")
        assert sr == row["sample_rate"]
        return wav.reshape(-1) if wav.ndim == 1 else wav.mean(1)


@dataclass
class Context:
    trials: dict[str, Any]
    trials_path: Path
    runs: list[Run]
    device: str
    options: dict[str, Any] = field(default_factory=dict)
    records: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)  # row -> item id -> fields

    def __post_init__(self):
        self.audio = TrialAudio(self.trials)

    @property
    def protocol(self) -> str:
        return self.trials["protocol"]

    def items(self, role: str | None = None, split: str | None = None) -> list[dict[str, Any]]:
        return [it for it in self.trials["items"]
                if (role is None or it["role"] == role) and (split is None or it["split"] == split)]

    def owners(self) -> list[tuple[str, Run | None]]:
        """("source", None) then (system name, run) for every run."""
        return [("source", None)] + [(r.name, r) for r in self.runs]

    def wav(self, owner: Run | None, item: dict[str, Any], sr: int) -> np.ndarray:
        if owner is None:
            return self.audio.source(item, sr)
        from anonbench.eval.protocol import resample

        return resample(owner.wav(item), owner.sample_rate, sr)

    def reference(self, item: dict[str, Any], sr: int) -> np.ndarray:
        return self.audio.reference(item, sr)

    def record(self, row: str, item_id: str, **fields: Any) -> None:
        self.records.setdefault(row, {}).setdefault(item_id, {}).update(fields)

    # ---- caches -------------------------------------------------------------
    def _cache_path(self, owner: Run | None, key: str, ext: str) -> Path:
        base = owner.dir / "cache" if owner is not None else self.trials_path.parent / "cache" / self.trials_path.stem
        return base / f"{key}.{ext}"

    def cached_arrays(
        self, owner: Run | None, key: str, items: Sequence[dict[str, Any]], sr: int,
        fn: Callable[[np.ndarray], np.ndarray], chunk: int = 256,
    ) -> dict[str, np.ndarray]:
        """{item id: fn(wav at sr)} for ``items``, cached per owner under ``key``."""
        path = self._cache_path(owner, key, "npz")
        have: dict[str, np.ndarray] = {}
        if path.exists():
            with np.load(path) as z:
                have = dict(zip(z["ids"].tolist(), z["values"]))
        todo = [it for it in items if it["id"] not in have]
        for b in range(0, len(todo), chunk):
            for it in todo[b : b + chunk]:
                have[it["id"]] = np.asarray(fn(self.wav(owner, it, sr)), dtype=np.float32)
            path.parent.mkdir(parents=True, exist_ok=True)
            ids = sorted(have)
            np.savez(path.with_suffix(".tmp.npz"), ids=np.array(ids), values=np.stack([have[i] for i in ids]))
            path.with_suffix(".tmp.npz").replace(path)
        return {it["id"]: have[it["id"]] for it in items}

    def cached_texts(
        self, owner: Run | None, key: str, items: Sequence[dict[str, Any]], sr: int,
        fn: Callable[[list[np.ndarray]], list[str]], chunk: int = 256,
    ) -> dict[str, str]:
        """{item id: text}, ``fn`` maps a list of wavs at sr to a list of texts."""
        path = self._cache_path(owner, key, "json")
        have: dict[str, str] = json.loads(path.read_text()) if path.exists() else {}
        todo = [it for it in items if it["id"] not in have]
        for b in range(0, len(todo), chunk):
            part = todo[b : b + chunk]
            for it, text in zip(part, fn([self.wav(owner, it, sr) for it in part])):
                have[it["id"]] = text
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".tmp").write_text(json.dumps(have))
            path.with_suffix(".tmp").replace(path)
        return {it["id"]: have[it["id"]] for it in items}


def free_gpu() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
