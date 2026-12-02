"""One-command StarVC evaluation: trials -> generate -> score.

    python -m starvc.eval.evaluate --export runs/stage3_joint/export \
        --pack packs/test_clean --out eval/stage3

Thin wrapper over the three steps used for every system (StarVC and baselines):

  1. starvc.eval.trials    fixed trial files in <out>/trials/ (or --trials-dir)
  2. starvc.eval.generate  StarVC outputs in <out>/<protocol>/
  3. starvc.eval.score     metrics -> <out>/<protocol>/scores.json, <out>/<protocol>.md

The VC-style protocol uses the same 200 source/target pairs as the first
evaluation (fixed by --seed). For a cross-system comparison, build the trials
once with starvc.eval.trials and point every generator at the same files.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from starvc.data.packed import PackedCorpus
from starvc.eval.trials import build_trials


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", required=True)
    p.add_argument("--pack", required=True, help="test pack (sources, VC-style targets, enrollment)")
    p.add_argument("--pool-pack", default=None, help="training pack for pool targets (default: <pack>/../train_clean_360)")
    p.add_argument("--out", required=True)
    p.add_argument("--trials-dir", default=None, help="existing trial files (default: build into <out>/trials)")
    p.add_argument("--protocols", nargs="+", default=["vc"], choices=["vc", "pool"])
    p.add_argument("--num-pairs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-seconds", type=float, default=2.0)
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--no-enroll", action="store_true", help="skip enrollment conversion (no EER-lazy)")
    p.add_argument("--no-audio", action="store_true", help="delete converted audio after scoring")
    p.add_argument("--no-dast", action="store_true")
    p.add_argument("--dast-preset", default=None)
    a = p.parse_args()

    from starvc.eval.generate import StarVCConverter
    from starvc.eval.protocol import run_generation
    from starvc.eval.score import score_runs

    out = Path(a.out)
    trials_dir = Path(a.trials_dir) if a.trials_dir else out / "trials"
    if not all((trials_dir / f"{name}.json").exists() for name in a.protocols):
        pool_pack = a.pool_pack or str(Path(a.pack).parent / "train_clean_360")
        trials = build_trials(
            PackedCorpus(a.pack), PackedCorpus(pool_pack), num_pairs=a.num_pairs, seed=a.seed,
            min_seconds=a.min_seconds, max_seconds=a.max_seconds,
        )
        trials_dir.mkdir(parents=True, exist_ok=True)
        for name, t in trials.items():
            if not (trials_dir / f"{name}.json").exists():
                (trials_dir / f"{name}.json").write_text(json.dumps(t, indent=1))

    export = Path(a.export).resolve()
    conv = StarVCConverter(export, seed=a.seed)
    roles = ["trial"] if a.no_enroll else ["trial", "enroll"]
    run_dirs = {}
    for name in a.protocols:
        run_dirs[name] = run_generation(
            conv, trials_dir / f"{name}.json", out / name, system="starvc", causal=False, latency_ms=None,
            batch_size=a.batch_size, config={"export": str(export), "seed": a.seed}, roles=roles,
        )
    del conv
    import torch

    torch.cuda.empty_cache()
    for name, d in run_dirs.items():
        score_runs(trials_dir / f"{name}.json", [d], table_path=out / f"{name}.md", batch_size=a.batch_size,
                   dast=not a.no_dast, dast_preset=a.dast_preset)
        if a.no_audio:
            shutil.rmtree(d / "audio")


if __name__ == "__main__":
    main()
