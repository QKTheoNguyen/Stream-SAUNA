"""Generation step for StarVC (see anonbench.eval.protocol for the output format).

    python -m starvc.eval.generate --export <run>/export \
        --trials eval/trials/vpc.json --out eval/starvc-exp007/vpc

Use --batch-size 1 for the run whose real-time factor you report: with
batching, each item's gen_seconds is the batch time divided by the batch size.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from anonbench.eval.protocol import run_generation


class StarVCConverter:
    def __init__(self, export: str | Path, device: str | None = None, seed: int = 0):
        from starvc.inference import StarVC

        self.vc = StarVC.from_pretrained(export, device)
        self.SAMPLE_RATE = self.vc.SAMPLE_RATE
        self.seed = seed

    def convert_items(
        self, sources: Sequence[np.ndarray], references: Sequence[np.ndarray], ids: Sequence[str]
    ) -> list[tuple[np.ndarray, str | None]]:
        vc = self.vc
        targets = [vc.speaker_embedding(torch.from_numpy(r)) for r in references]
        # Seed from the first id so results do not depend on resume points.
        seed = self.seed + int.from_bytes(hashlib.sha256(ids[0].encode()).digest()[:4], "big")
        outs = vc.convert_batch([torch.from_numpy(s) for s in sources], targets, seed=seed)
        return [(w.numpy(), t) for w, t in outs]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", required=True)
    p.add_argument("--trials", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--system", default=None, help="name in result tables (default: starvc-<export parent dirs>)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--roles", nargs="+", default=["trial", "enroll"])
    p.add_argument("--limit", type=int, default=None, help="convert only the first N items (smoke tests)")
    a = p.parse_args()

    export = Path(a.export).resolve()
    system = a.system or "starvc-" + "-".join(export.parts[-3:-1])
    conv = StarVCConverter(export, seed=a.seed)
    run_generation(
        conv, a.trials, a.out, system=system, causal=False, latency_ms=None, batch_size=a.batch_size,
        config={"export": str(export), "seed": a.seed}, roles=a.roles, limit=a.limit,
    )


if __name__ == "__main__":
    main()
