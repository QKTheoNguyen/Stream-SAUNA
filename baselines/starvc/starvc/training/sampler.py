"""Length-bucketed, DDP-aware batch sampler with an audio-seconds budget."""

from __future__ import annotations

import random
from typing import Iterator, Sequence


class BucketBatchSampler:
    """Batches of similar-length utterances, each at most ``max_samples`` padded.

    Utterances are shuffled, split into chunks of ``bucket_size``, sorted by
    length inside each chunk, then greedily batched. Batches are shuffled and
    dealt round-robin to ranks (the remainder is dropped so ranks stay in step).
    """

    def __init__(
        self,
        lengths: Sequence[int],
        max_samples: int,
        bucket_size: int = 2000,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.lengths = list(lengths)
        self.max_samples = max_samples
        self.bucket_size = bucket_size
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(order)
        batches: list[list[int]] = []
        for start in range(0, len(order), self.bucket_size):
            chunk = sorted(order[start : start + self.bucket_size], key=self.lengths.__getitem__)
            batch: list[int] = []
            longest = 0
            for i in chunk:
                n = max(longest, self.lengths[i])
                if batch and n * (len(batch) + 1) > self.max_samples:
                    batches.append(batch)
                    batch, n = [], self.lengths[i]
                batch.append(i)
                longest = n
            if batch:
                batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        usable = len(batches) - len(batches) % self.world_size
        return batches[self.rank : usable : self.world_size]

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches())

    def __len__(self) -> int:
        return len(self._batches())
