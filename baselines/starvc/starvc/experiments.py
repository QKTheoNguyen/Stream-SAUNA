"""Versioned experiments: each run lives in ``$STARVC_DATA/runs/<experiment>/<stage>``.

An experiment file ``baselines/starvc/configs/experiments/expNNN-<slug>.yaml`` lists stages in
order. Each stage is overrides on ``baselines/starvc/configs/train/<stage>.yaml`` or a reuse of
another experiment's run; ``init_from`` chains to the previous stage::

    description: Higher speaker-adapter dropout
    keep_checkpoints: false                  # optional, all stages
    stages:
      stage1_asr: {reuse: exp000-baseline}
      stage2_vc:
        model.speaker_adapter.dropout: 0.3
      stage3_joint: {}

    python -m starvc.experiments launch baselines/starvc/configs/experiments/exp003-x.yaml [--dry-run] [--fresh]
    python -m starvc.experiments list
    python -m starvc.experiments next                # next free experiment number

A relaunch resumes unfinished stages with the same config, skips finished
ones, and refuses changed ones unless ``--fresh``, which moves the old run to
``<stage>_old-<timestamp>``. Once a stage is (re)trained, the stages after it
are retrained too.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from starvc.training import meta as M
from starvc.training.config import TrainConfig, expand_env

STARVC_ROOT = Path(__file__).resolve().parents[1]  # baselines/starvc
REPO = STARVC_ROOT.parents[1]  # repo root: local.env, scripts/submit.sh
EXPERIMENTS = STARVC_ROOT / "configs" / "experiments"
STAGES = STARVC_ROOT / "configs" / "train"
NAME = re.compile(r"^exp(\d{3})-[a-z0-9][a-z0-9-]*$")
STAGE_DIR = re.compile(r"^stage\d+_[a-z0-9_]+$")


def runs_root() -> Path:
    return Path(expand_env("${STARVC_DATA}/runs"))


# ------------------------------------------------------------------ planning


@dataclass
class StagePlan:
    stage: str
    run_dir: Path
    action: str  # reuse | done | train | resume | conflict
    config: TrainConfig | None = None
    reason: str = ""
    diff: list[str] = field(default_factory=list)


def load_experiment(path: str | Path) -> tuple[str, dict[str, Any]]:
    path = Path(path)
    name = path.stem
    if not NAME.match(name):
        raise ValueError(f"Experiment file must be named expNNN-<slug>.yaml (lowercase), got {path.name}")
    spec = yaml.safe_load(path.read_text()) or {}
    unknown = set(spec) - {"description", "keep_checkpoints", "sbatch", "stages"}
    if unknown:
        raise KeyError(f"Unknown experiment keys: {sorted(unknown)}")
    if not spec.get("stages"):
        raise ValueError(f"{path}: no stages")
    return name, spec


def check_number(name: str, root: Path | None = None) -> None:
    """The experiment number must not be used by another slug (files or run folders)."""
    num = NAME.match(name).group(1)
    taken = {p.stem for p in EXPERIMENTS.glob(f"exp{num}-*.yaml")}
    if root is not None and root.exists():
        taken |= {p.name for p in root.glob(f"exp{num}-*") if p.is_dir()}
    if taken - {name}:
        raise ValueError(f"exp{num} is already used by {sorted(taken - {name})}; next free: {next_name()}")


def next_name(root: Path | None = None) -> str:
    nums = [int(m.group(1)) for p in EXPERIMENTS.glob("exp*.yaml") if (m := NAME.match(p.stem))]
    if root is None and "STARVC_DATA" in os.environ:
        root = runs_root()
    if root is not None and root.exists():
        nums += [int(m.group(1)) for p in root.iterdir() if (m := NAME.match(p.name))]
    return f"exp{max(nums, default=-1) + 1:03d}-<slug>"


def plan(path: str | Path, root: Path | None = None) -> tuple[str, list[StagePlan]]:
    root = root or runs_root()
    name, spec = load_experiment(path)
    check_number(name, root)
    plans: list[StagePlan] = []
    upstream_retrained = False
    for stage, body in spec["stages"].items():
        body = dict(body or {})
        prev = plans[-1].run_dir / "export" if plans else None
        if "reuse" in body:
            if set(body) != {"reuse"}:
                raise ValueError(f"{stage}: 'reuse' cannot be combined with overrides")
            run_dir = root / body["reuse"] / stage
            if not (run_dir / "export" / "model.safetensors").exists():
                raise FileNotFoundError(f"{stage}: reused run {run_dir} has no export")
            if upstream_retrained:
                raise ValueError(f"{stage}: cannot reuse a stage after a stage that is trained here")
            plans.append(StagePlan(stage, run_dir, "reuse", reason=f"from {body['reuse']}"))
            continue

        base = STAGES / f"{stage}.yaml"
        if not base.exists():
            raise FileNotFoundError(f"{stage}: no base config {base}")
        overrides = {
            "name": stage,
            "output_dir": str(root / name),
            "experiment": name,
            "description": spec.get("description", ""),
            **({"trainer.keep_checkpoints": spec["keep_checkpoints"]} if "keep_checkpoints" in spec else {}),
            **body,
        }
        if prev is not None:
            overrides["init_from"] = str(prev)
        cfg = TrainConfig.from_yaml(base, overrides)
        if prev is None and cfg.init_from and not Path(cfg.init_from).exists():
            raise ValueError(f"{stage}: first stage inits from {cfg.init_from}, which does not exist; add the previous stage (e.g. as reuse)")
        p = StagePlan(stage, cfg.run_dir, "train", cfg)

        old = M.saved_config(p.run_dir)
        status = M.read_meta(p.run_dir).get("status")
        if old is not None:
            p.diff = M.config_diff(old, cfg.resolved_dict())
            if upstream_retrained:
                p.action, p.reason = "conflict", "previous stage is retrained"
            elif p.diff:
                p.action, p.reason = "conflict", "config changed: " + ", ".join(p.diff)
            elif status == "done":
                p.action, p.reason = "done", "finished, same config"
            else:
                p.action, p.reason = "resume", f"same config, status {status or 'not started'}"
        elif p.run_dir.exists() and any(p.run_dir.iterdir()):
            p.action, p.reason = "conflict", "folder exists without a saved config"
        upstream_retrained |= p.action != "done"
        plans.append(p)
    return name, plans


# ----------------------------------------------------------------- launching


def queued_job_names() -> set[str]:
    try:
        out = subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return set()
    return set(out.split())


def job_name(experiment: str, stage: str) -> str:
    return f"{experiment}.{stage}"


def launch(path: str | Path, dry_run: bool = False, fresh: bool = False, after: str | None = None) -> list[str]:
    name, plans = plan(path)
    sbatch_opts = [str(o) for o in load_experiment(path)[1].get("sbatch", [])]
    queued = queued_job_names()
    for p in plans:
        if p.action in ("train", "resume", "conflict") and job_name(name, p.stage) in queued:
            raise RuntimeError(f"{job_name(name, p.stage)} is already queued or running")
    conflicts = [p for p in plans if p.action == "conflict"]

    print(f"{name}  ({'dry run' if dry_run else 'launch'})")
    for p in plans:
        action = "train (fresh)" if p.action == "conflict" and fresh else p.action
        print(f"  {p.stage:14s} {action:14s} {p.run_dir}  {p.reason}")
        if p.config is not None and p.action != "done":
            print(f"  {'':14s} init_from: {p.config.init_from}")
    if conflicts and not fresh:
        raise SystemExit("Refusing to overwrite: rerun with --fresh to move the old run(s) aside, or use a new experiment name.")
    if dry_run:
        for p in plans:
            if p.config is not None and p.action != "done":
                print(f"\n# {p.stage} resolved config\n" + yaml.safe_dump(p.config.resolved_dict(), sort_keys=False))
        return []

    job_ids: list[str] = []
    dep: str | None = after  # first trained stage waits for this job (e.g. feature extraction)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for p in plans:
        if p.action in ("reuse", "done"):
            continue
        if p.action == "conflict":
            aside = p.run_dir.with_name(f"{p.stage}_old-{stamp}")
            p.run_dir.rename(aside)
            print(f"  moved {p.run_dir} -> {aside}")
        p.run_dir.mkdir(parents=True, exist_ok=True)
        cfg_file = p.run_dir / M.CONFIG
        cfg_file.write_text(yaml.safe_dump(p.config.resolved_dict(), sort_keys=False))
        if p.action != "resume":
            M.update_meta(p.run_dir, experiment=name, stage=p.stage, description=p.config.description, status="queued")
        cmd = [str(REPO / "scripts" / "submit.sh"), "train", "--parsable", f"--job-name={job_name(name, p.stage)}", *sbatch_opts]
        if dep:
            cmd.append(f"--dependency=afterok:{dep}")
        cmd += ["--", str(cfg_file)]
        dep = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().split(";")[0]
        job_ids.append(dep)
        print(f"  submitted {p.stage}: job {dep}")
    if not job_ids:
        print("  nothing to train")
    return job_ids


# ------------------------------------------------------------------- listing


def _status(meta: dict[str, Any], queued: set[str]) -> str:
    status = meta.get("status", "?")
    if status in ("running", "queued") and job_name(meta.get("experiment") or "", meta.get("stage") or "") not in queued:
        return "interrupted"
    return status


def list_experiments(root: Path | None = None) -> str:
    root = root or runs_root()
    queued = queued_job_names()
    lines = [f"{'experiment':28s} {'stage':14s} {'status':12s} {'best':>16s} {'steps':>7s} {'git':9s} started"]
    names = sorted({p.name for p in root.iterdir() if NAME.match(p.name)} | {p.stem for p in EXPERIMENTS.glob("exp*.yaml")})
    for name in names:
        spec_file = EXPERIMENTS / f"{name}.yaml"
        spec = yaml.safe_load(spec_file.read_text()) if spec_file.exists() else {}
        stages = list((spec or {}).get("stages", {}))
        exp_dir = root / name
        if exp_dir.exists():
            stages += sorted(p.name for p in exp_dir.iterdir() if STAGE_DIR.match(p.name) and p.name not in stages)
        desc = (spec or {}).get("description", "")
        first = True
        for stage in stages:
            body = ((spec or {}).get("stages", {}) or {}).get(stage) or {}
            label = name if first else ""
            first = False
            if "reuse" in body:
                lines.append(f"{label:28s} {stage:14s} {'reuse':12s} {'-> ' + body['reuse']}")
                continue
            m = M.read_meta(exp_dir / stage)
            r = m.get("result", {})
            best = f"{r['best_value']:.3f} @{r['best_step']}" if "best_value" in r else ""
            steps = str(r.get("final_step", "")) + ("*" if r.get("stopped_early") else "")
            git = m.get("git", {})
            commit = (git.get("commit") or "")[:7] + ("+" if git.get("dirty") else "")
            started = (m.get("jobs") or [{}])[0].get("started", "")
            lines.append(f"{label:28s} {stage:14s} {_status(m, queued) if m else 'not run':12s} {best:>16s} {steps:>7s} {commit:9s} {started}")
        if desc:
            lines.append(f"{'':28s} {desc}")
    lines.append("best = monitored val metric @ step; * = stopped early; git + = uncommitted changes (code.patch in run)")
    return "\n".join(lines)


def resolve_export(ref: str, root: Path | None = None) -> tuple[str, Path]:
    """``expNNN-slug`` (last trained stage), ``expNNN-slug/stage``, a legacy run name, or an export dir."""
    path = Path(ref)
    if path.is_dir() and (path / "model.safetensors").exists():
        return f"{path.parent.parent.name}/{path.parent.name}", path
    root = root or runs_root()
    exp, _, stage = ref.partition("/")
    if not stage and NAME.match(exp):
        done = sorted(p.name for p in (root / exp).iterdir() if STAGE_DIR.match(p.name) and (p / "export").exists())
        if not done:
            raise FileNotFoundError(f"No finished stage in {root / exp}")
        stage = done[-1]
    run = root / exp / stage if stage else root / exp
    if not (run / "export").exists():
        raise FileNotFoundError(f"No export in {run}")
    return (f"{exp}/{stage}" if stage else exp), run / "export"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    lp = sub.add_parser("launch")
    lp.add_argument("file")
    lp.add_argument("--dry-run", action="store_true")
    lp.add_argument("--fresh", action="store_true", help="move changed runs aside and retrain them")
    lp.add_argument("--after", metavar="JOBID", help="start the first trained stage after this job succeeds")
    sub.add_parser("list")
    sub.add_parser("next")
    a = p.parse_args(argv)
    if a.cmd == "launch":
        launch(a.file, a.dry_run, a.fresh, a.after)
    elif a.cmd == "list":
        print(list_experiments())
    else:
        print(next_name())


if __name__ == "__main__":
    sys.exit(main())
