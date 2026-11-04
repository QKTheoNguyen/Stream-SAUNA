"""Training dataset over one or more packs, with cached codes and speaker embeddings."""

from __future__ import annotations

import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from starvc.config import ModelConfig
from starvc.data.packed import PackedCorpus, cache_name


class StarVCDataset(Dataset):
    """Each item is one utterance, assigned the ASR task with ``asr_prob``.

    VC items use the utterance's own codes as target and the speaker embedding
    of a *different* utterance of the same speaker, so the model cannot copy
    the timbre from the source frames alone.
    """

    def __init__(
        self,
        packs: list[str | Path],
        cfg: ModelConfig,
        tokenizer,
        asr_prob: float = 0.0,
        same_utterance_ref: bool = False,
        seed: int = 0,
    ):
        self.corpora = [PackedCorpus(p) for p in packs]
        for c in self.corpora:
            if c.sample_rate != cfg.sample_rate:
                raise ValueError(f"{c.root} is {c.sample_rate} Hz, model expects {cfg.sample_rate} Hz")
        self.codes_name = cache_name("codec", cfg.codec)
        self.spk_name = cache_name("speaker_encoder", cfg.speaker_encoder)
        self.tokenizer = tokenizer
        self.asr_prob = asr_prob
        self.same_utterance_ref = same_utterance_ref
        self.seed = seed
        self._rng: random.Random | None = None
        self._rng_pid: int | None = None

        self.items: list[tuple[int, int]] = []
        by_speaker: dict[str, list[int]] = defaultdict(list)
        for ci, c in enumerate(self.corpora):
            for name in (self.codes_name, self.spk_name):
                if not c.has_features(name):
                    raise FileNotFoundError(f"{c.root} lacks features/{name}; run starvc.data.extract")
            for ri, row in enumerate(c.rows):
                by_speaker[row["speaker"]].append(len(self.items))
                self.items.append((ci, ri))
        self.by_speaker = dict(by_speaker)

    def __len__(self) -> int:
        return len(self.items)

    @property
    def rng(self) -> random.Random:
        # Reseeded per process: DataLoader workers (and DDP ranks, via
        # torch.initial_seed) must not all draw the same tasks/references.
        if self._rng is None or self._rng_pid != os.getpid():
            self._rng = random.Random(self.seed * 1_000_003 + torch.initial_seed())
            self._rng_pid = os.getpid()
        return self._rng

    def num_samples(self, idx: int) -> int:
        ci, ri = self.items[idx]
        return self.corpora[ci].rows[ri]["num_samples"]

    def _row(self, idx: int) -> dict[str, Any]:
        ci, ri = self.items[idx]
        return self.corpora[ci].rows[ri]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ci, ri = self.items[idx]
        corpus = self.corpora[ci]
        row = corpus.rows[ri]
        task = "asr" if self.rng.random() < self.asr_prob else "vc"
        item = {
            "id": row["id"],
            "task": task,
            "wav": torch.from_numpy(corpus.audio(ri)),
            "text_ids": torch.tensor(self.tokenizer.encode(row["text"]), dtype=torch.long),
            "codes": None,
            "speaker_emb": None,
        }
        if task == "vc":
            item["codes"] = torch.from_numpy(corpus.features(self.codes_name)[ri].astype(np.int64)).T
            ref = idx
            if not self.same_utterance_ref:
                others = [j for j in self.by_speaker[row["speaker"]] if j != idx]
                ref = self.rng.choice(others) if others else idx
            rci, rri = self.items[ref]
            emb = self.corpora[rci].features(self.spk_name)[rri].astype(np.float32)
            item["speaker_emb"] = torch.from_numpy(emb[0] if emb.shape[0] == 1 else emb)
        return item


def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    wavs = [it["wav"] for it in items]
    batch: dict[str, Any] = {
        "ids": [it["id"] for it in items],
        "tasks": [it["task"] for it in items],
        "source_wav": torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True),
        "source_lens": torch.tensor([w.numel() for w in wavs]),
        "text_ids": [it["text_ids"] for it in items],
        "codes": [it["codes"] for it in items],
    }
    embs = [it["speaker_emb"] for it in items]
    ref = next((e for e in embs if e is not None), None)
    if ref is not None:
        # ASR rows get zeros; the model ignores their speaker slot.
        batch["speaker_emb"] = torch.stack([e if e is not None else torch.zeros_like(ref) for e in embs])
    return batch
