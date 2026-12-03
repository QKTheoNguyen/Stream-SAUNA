"""LibriTTS-R packs as the data source of upstream's StreamVoiceAnon trainers.

Upstream streams Emilia through ``dataloaders.hf_stream_dataloader``. Here the
same ``PseudoDataset`` (resampling to 44.1 kHz, Whisper text tokens, mel,
duration filter) and ``collate`` are fed from anonbench packs instead, so the
batches have exactly upstream's format.

Differences from upstream, both deliberate:
  * Every rank and DataLoader worker reads a disjoint shard. Upstream builds the
    loader with rank 0 / world 1 in every process, so all GPUs see the same
    stream (correct gradients, wasted GPUs).
  * Epochs are explicit and seeded (``epoch``), so a resumed run continues the
    data order of its epoch counter instead of restarting a stream.
"""

from __future__ import annotations

import random
from typing import Iterator

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from anonbench.data.packed import PackedCorpus


class PackSource(IterableDataset):
    """Yields upstream's raw records ({audio, sr, text, language}) from packs."""

    def __init__(self, packs: list[str], *, rank: int = 0, world_size: int = 1, seed: int = 0,
                 epoch: int = 0, shuffle: bool = True, repeat: bool = True, limit: int | None = None):
        self.packs = [PackedCorpus(p) for p in packs]
        self.index = [(p, i) for p, c in enumerate(self.packs) for i in range(len(c))]
        if limit is not None:
            self.index = random.Random(seed).sample(self.index, min(limit, len(self.index)))
        self.rank, self.world_size = rank, world_size
        self.seed, self.epoch = seed, epoch
        self.shuffle, self.repeat = shuffle, repeat

    def __len__(self) -> int:
        return len(self.index)

    def _epoch_order(self, epoch: int) -> list[tuple[int, int]]:
        order = list(self.index)
        if self.shuffle:
            random.Random(self.seed * 100_003 + epoch).shuffle(order)
        worker = get_worker_info()
        n_workers, worker_id = (worker.num_workers, worker.id) if worker else (1, 0)
        shard, n_shards = self.rank * n_workers + worker_id, self.world_size * n_workers
        return order[shard::n_shards]

    def __iter__(self) -> Iterator[dict]:
        epoch = self.epoch
        while True:
            for p, i in self._epoch_order(epoch):
                corpus = self.packs[p]
                yield {"audio": corpus.audio(i), "sr": corpus.sample_rate,
                       "text": corpus.rows[i]["text"], "language": "en"}
            epoch += 1
            if not self.repeat:
                return


def build_pack_dataloader(
    packs: list[str],
    *,
    batch_size: int,
    preprocess_params: dict,
    rank: int = 0,
    world_size: int = 1,
    num_workers: int = 4,
    epoch: int = 0,
    seed: int = 0,
    train: bool = True,
    limit: int | None = None,
) -> DataLoader:
    """Upstream-format batches: (texts, text_ids, text_lens, mels, mel_lens, langs, waves, wave_lens)."""
    from dataloaders.hf_stream_dataloader import PseudoDataset, collate  # upstream, via sys.path

    source = PackSource(packs, rank=rank, world_size=world_size, seed=seed, epoch=epoch,
                        shuffle=train, repeat=train, limit=limit)
    dataset = PseudoDataset(source, **preprocess_params)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=train,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        prefetch_factor=4 if num_workers > 0 else None,
        persistent_workers=False,
    )
