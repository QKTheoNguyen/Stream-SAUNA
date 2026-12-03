"""Training dataset over one or more packs, with cached codes and speaker embeddings."""

from __future__ import annotations

import glob
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from starvc.config import ModelConfig
from anonbench.data.packed import PackedCorpus, cache_name


class StarVCDataset(Dataset):
    """Each item is one utterance, assigned the ASR task with ``asr_prob``.

    VC items use the utterance's own codes as target and the speaker embedding
    of a *different* utterance of the same speaker. With ``parallel_packs``
    (see ``anonbench.data.parallel``), a VC item uses, with probability
    ``parallel_prob``, the same utterance re-voiced as another speaker:

    - ``parallel_side="target"`` (paper): the real utterance is the source and
      the copy is the target (its codes), with the speaker embedding of another
      copy in the same voice. Real sources are then paired with other voices.
    - ``parallel_side="source"``: the copy is the source and the real
      utterance the target. The source's domain (synthetic or real) then
      tells the model whether to convert, so real inputs keep their voice.
    """

    def __init__(
        self,
        packs: list[str | Path],
        cfg: ModelConfig,
        tokenizer,
        asr_prob: float = 0.0,
        same_utterance_ref: bool = False,
        seed: int = 0,
        parallel_packs: list[str | Path] = (),
        parallel_prob: float = 0.0,
        parallel_side: str = "source",
        perturb_prob: float = 0.0,
    ):
        if parallel_side not in ("source", "target"):
            raise ValueError(f"parallel_side must be 'source' or 'target', got {parallel_side!r}")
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

        # id -> (parallel corpus, row) for the synthetic re-voiced copies.
        self.parallel_prob = parallel_prob
        self.parallel_side = parallel_side
        self.perturb_prob = perturb_prob
        self.sample_rate = cfg.sample_rate
        self.parallel: dict[str, tuple[PackedCorpus, int]] = {}
        # voice -> copies in that voice: speaker references for parallel targets.
        self.by_voice: dict[str, list[tuple[PackedCorpus, int]]] = defaultdict(list)
        dirs = sorted({d for p in parallel_packs for d in (glob.glob(str(p)) or [str(p)])})
        for d in dirs:
            c = PackedCorpus(d)
            if c.sample_rate != cfg.sample_rate:
                raise ValueError(f"{c.root} is {c.sample_rate} Hz, model expects {cfg.sample_rate} Hz")
            if parallel_side == "target" and parallel_prob > 0:
                for name in (self.codes_name, self.spk_name):
                    if not c.has_features(name):
                        raise FileNotFoundError(f"{c.root} lacks features/{name}; run starvc.data.extract on the parallel packs")
            for ri, row in enumerate(c.rows):
                self.parallel[row["id"]] = (c, ri)
                self.by_voice[row["voice"]].append((c, ri))
        if parallel_prob > 0:
            covered = sum(self._row(i)["id"] in self.parallel for i in range(len(self.items)))
            if covered == 0:
                raise ValueError(f"parallel_prob={parallel_prob} but no parallel audio found in {list(parallel_packs)}")
            self.parallel_coverage = covered / len(self.items)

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
        copy = None
        if task == "vc" and self.parallel_prob > 0 and row["id"] in self.parallel and self.rng.random() < self.parallel_prob:
            copy = self.parallel[row["id"]]
        to_target = copy is not None and self.parallel_side == "target"
        wav = corpus.audio(ri) if copy is None or to_target else copy[0].audio(copy[1])
        perturbed = task == "vc" and self.perturb_prob > 0 and self.rng.random() < self.perturb_prob
        if perturbed:
            from starvc.data.perturb import perturb

            wav = perturb(wav, self.sample_rate, self.rng)
        item = {
            "id": row["id"],
            "task": task,
            "parallel": copy is not None,
            "perturbed": perturbed,
            "wav": torch.from_numpy(wav),
            "text_ids": torch.tensor(self.tokenizer.encode(row["text"]), dtype=torch.long),
            "codes": None,
            "speaker_emb": None,
        }
        if task == "vc" and to_target:
            pc, pri = copy
            item["codes"] = torch.from_numpy(pc.features(self.codes_name)[pri].astype(np.int64)).T
            ref = (pc, pri)
            if not self.same_utterance_ref:
                others = [r for r in self.by_voice[pc.rows[pri]["voice"]] if r != (pc, pri)]
                ref = self.rng.choice(others) if others else ref
            emb = ref[0].features(self.spk_name)[ref[1]].astype(np.float32)
            item["speaker_emb"] = torch.from_numpy(emb[0] if emb.shape[0] == 1 else emb)
        elif task == "vc":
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
        "parallel": torch.tensor([it.get("parallel", False) for it in items]),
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
