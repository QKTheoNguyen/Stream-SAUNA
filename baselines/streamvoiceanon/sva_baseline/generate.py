"""Generation step for StreamVoiceAnon (output format: anonbench.eval.protocol).

Run in the SVA venv (setup_env.sh), on a GPU node:

    python -m sva_baseline.generate --trials eval/trials/vpc.json \
        --out eval/sva-pretrained/vpc                               # pinned upstream weights
    python -m sva_baseline.generate --trials eval/trials/vpc.json --out eval/sva-librittsr/vpc \
        --system sva-librittsr --checkpoint <run>/export/arvc.safetensors \
        --content-encoder <asr run>/export/content_encoder.safetensors

Sources and references come from the packs (16 or 24 kHz) and are resampled to
44.1 kHz. Each item is converted alone in simulated streaming, so gen_seconds
is a per-utterance wall-clock time (pass --compile for the run whose RTF you
report; it compiles the AR decoder once, taking a few minutes).
"""

from __future__ import annotations

import argparse
import os
from typing import Sequence

import numpy as np


class SVAConverter:
    def __init__(self, sva):
        self.sva = sva
        self.SAMPLE_RATE = sva.SAMPLE_RATE

    def convert_items(
        self, sources: Sequence[np.ndarray], references: Sequence[np.ndarray], ids: Sequence[str]
    ) -> list[tuple[np.ndarray, str | None]]:
        out = []
        for src, ref, item_id in zip(sources, references, ids):
            self.sva.set_target(ref)
            out.append((self.sva.convert(src, seed_id=item_id).numpy(), None))
        return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--system", default=None, help="name in result tables (default: sva-pretrained or sva-custom)")
    p.add_argument("--checkpoint", default=None, help="voice-conversion model weights (default: pinned upstream)")
    p.add_argument("--content-encoder", default=None, help="content encoder weights (default: pinned upstream)")
    p.add_argument("--compile", action="store_true", help="torch.compile the AR decoder (upstream's timing setup)")
    p.add_argument("--roles", nargs="+", default=["trial", "enroll"])
    p.add_argument("--limit", type=int, default=None, help="convert only the first N items (smoke tests)")
    a = p.parse_args()

    os.environ.setdefault("TQDM_DISABLE", "1")  # upstream prints a progress bar per utterance
    from anonbench.eval.protocol import run_generation

    from sva_baseline.anonymizer import StreamVoiceAnon

    sva = StreamVoiceAnon.from_pretrained(a.checkpoint, a.content_encoder, compile_ar=a.compile)
    custom = a.checkpoint or a.content_encoder
    system = a.system or ("sva-custom" if custom else "sva-pretrained")
    run_generation(
        SVAConverter(sva), a.trials, a.out, system=system, causal=True, latency_ms=sva.latency_ms,
        batch_size=1, config=sva.info, roles=a.roles, limit=a.limit,
    )


if __name__ == "__main__":
    main()
