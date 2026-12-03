"""One-command StarVC evaluation: generate -> score, on prebuilt trial files.

    python -m starvc.eval.evaluate --export runs/stage3_joint/export \
        --trials-dir $STARVC_DATA/eval/trials --out $STARVC_DATA/eval/stage3

Thin wrapper over the steps used for every system (StarVC and baselines):

  1. anonbench.eval.trials    fixed trial files (built once, see that module)
  2. starvc.eval.generate  StarVC outputs in <out>/<protocol>/
  3. anonbench.eval.score     metrics -> <out>/<protocol>/scores.json, <out>/<protocol>.md
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from anonbench.eval.trials import PROTOCOLS


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", required=True)
    p.add_argument("--trials-dir", required=True, help="directory with <protocol>.json from anonbench.eval.trials")
    p.add_argument("--out", required=True)
    p.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=PROTOCOLS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--no-audio", action="store_true", help="delete converted audio after scoring")
    p.add_argument("--dast-preset", default=None)
    a = p.parse_args()

    from starvc.eval.generate import StarVCConverter
    from anonbench.eval.metrics import free_gpu
    from anonbench.eval.protocol import run_generation
    from anonbench.eval.score import score_runs

    out = Path(a.out)
    trials_dir = Path(a.trials_dir)
    export = Path(a.export).resolve()
    conv = StarVCConverter(export, seed=a.seed)
    run_dirs = {}
    for name in a.protocols:
        run_dirs[name] = run_generation(
            conv, trials_dir / f"{name}.json", out / name, system="starvc", causal=False, latency_ms=None,
            batch_size=a.batch_size, config={"export": str(export), "seed": a.seed},
        )
    del conv
    free_gpu()
    for name, d in run_dirs.items():
        score_runs(trials_dir / f"{name}.json", [d], table_path=out / f"{name}.md", batch_size=a.batch_size,
                   dast_preset=a.dast_preset)
        if a.no_audio:
            shutil.rmtree(d / "audio")


if __name__ == "__main__":
    main()
