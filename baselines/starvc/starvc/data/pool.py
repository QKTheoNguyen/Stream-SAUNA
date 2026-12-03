"""Build the target-speaker pool (mean cached embedding per speaker) for an export.

    python -m starvc.data.pool --export runs/stage3_joint/export --packs packs/train_clean_100 packs/train_clean_360
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from starvc.config import ModelConfig
from anonbench.data.packed import PackedCorpus, cache_name
from starvc.inference import POOL_FILE, save_pool


def build_pool(packs: list[str | Path], cfg: ModelConfig) -> dict[str, torch.Tensor]:
    name = cache_name("speaker_encoder", cfg.speaker_encoder)
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = defaultdict(int)
    for pack in packs:
        corpus = PackedCorpus(pack)
        feats = corpus.features(name)
        for i, row in enumerate(corpus.rows):
            e = feats[i].astype(np.float64)
            e = e[0] if e.shape[0] == 1 else e
            spk = row["speaker"]
            sums[spk] = sums[spk] + e if spk in sums else e
            counts[spk] += 1
    return {spk: torch.from_numpy(sums[spk] / counts[spk]).float() for spk in sums}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", required=True)
    p.add_argument("--packs", nargs="+", required=True)
    a = p.parse_args()
    cfg = ModelConfig.from_yaml(Path(a.export) / "config.yaml")
    pool = build_pool(a.packs, cfg)
    save_pool(Path(a.export) / POOL_FILE, pool)
    print(f"{len(pool)} speakers -> {Path(a.export) / POOL_FILE}")


if __name__ == "__main__":
    main()
