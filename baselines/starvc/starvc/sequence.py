"""Text + multi-codebook output grid with the MusicGen delay pattern.

Grid rows: row 0 is text, rows 1..K are audio codebooks. Columns are 12.5 Hz
output steps (one per codec frame).

    step:  0    1    2    3   ...
    text:  t0   t1   t2   EOS  PAD ...
    a1:    BOS  c0   c1   c2  ...  EOS  PAD      (delay 1)
    a2:    BOS  BOS  c0   c1  ...       EOS PAD  (delay 2)

Text starts at step 0, so every text token precedes the audio of the same step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StreamSpec:
    codebook_size: int
    delays: tuple[int, ...]
    text_eos: int
    text_pad: int

    @property
    def num_codebooks(self) -> int:
        return len(self.delays)

    @property
    def max_delay(self) -> int:
        return max(self.delays)

    @property
    def audio_bos(self) -> int:
        return self.codebook_size

    @property
    def audio_eos(self) -> int:
        return self.codebook_size + 1

    @property
    def audio_pad(self) -> int:
        return self.codebook_size + 2

    @property
    def audio_vocab_size(self) -> int:
        return self.codebook_size + 3


def build_grid(
    text: torch.Tensor, codes: torch.Tensor | None, spec: StreamSpec
) -> tuple[torch.Tensor, torch.Tensor]:
    """text (L,), codes (K, T) or None (text-only task).

    Returns grid (1+K, S) long and loss mask (1+K, S) bool. The mask covers
    real text tokens + EOS, and real codes + EOS; BOS and PAD are excluded
    because generation forces them.
    """
    K = spec.num_codebooks
    L = text.numel()
    if codes is None:
        S = L + 1
        T = 0
    else:
        assert codes.shape[0] == K, f"expected {K} codebooks, got {codes.shape[0]}"
        T = codes.shape[1]
        S = max(L + 1, T + spec.max_delay + 1)

    grid = torch.empty(1 + K, S, dtype=torch.long)
    mask = torch.zeros(1 + K, S, dtype=torch.bool)

    grid[0].fill_(spec.text_pad)
    grid[0, :L] = text
    grid[0, L] = spec.text_eos
    mask[0, : L + 1] = True

    if codes is None:
        grid[1:].fill_(spec.audio_pad)
        return grid, mask

    for k, d in enumerate(spec.delays):
        row = grid[1 + k]
        row[:d] = spec.audio_bos
        row[d : d + T] = codes[k]
        row[d + T] = spec.audio_eos
        row[d + T + 1 :] = spec.audio_pad
        mask[1 + k, d : d + T + 1] = True
    return grid, mask


def undelay(audio_rows: torch.Tensor, num_frames: int, spec: StreamSpec) -> torch.Tensor:
    """audio_rows (K, S) delayed -> codes (K, num_frames)."""
    return torch.stack(
        [audio_rows[k, d : d + num_frames] for k, d in enumerate(spec.delays)]
    )
