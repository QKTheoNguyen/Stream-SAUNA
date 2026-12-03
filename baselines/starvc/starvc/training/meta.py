"""Run bookkeeping: ``meta.json`` (status, git state, best checkpoint) and config comparison.

Used by the training entry point and by ``starvc.experiments``; imports no
training dependencies.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

META = "meta.json"
CONFIG = "train_config.yaml"
REPO = Path(__file__).resolve().parents[4]  # repo root (git state covers every package)
# Keys that change neither the data nor the optimization of a run: a relaunch
# that differs only in these resumes. max_steps may be raised to train longer.
IGNORED_KEYS = {"optim.max_steps", "trainer.devices", "trainer.num_nodes", "trainer.keep_checkpoints", "description"}
# Keys added after some runs were saved: missing from a saved config counts as this value.
ADDED_KEYS = {
    "data.parallel_packs": [],
    "stage.parallel_prob": 0.0,
    "stage.parallel_side": "source",
    "init_skip": [],
    "stage.same_utterance_ref": False,
    "stage.perturb_prob": 0.0,
}


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_meta(run_dir: Path) -> dict[str, Any]:
    f = Path(run_dir) / META
    return json.loads(f.read_text()) if f.exists() else {}


def update_meta(run_dir: Path, **fields: Any) -> dict[str, Any]:
    meta = read_meta(run_dir) | fields
    tmp = Path(run_dir) / (META + ".tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(Path(run_dir) / META)
    return meta


def git_state(run_dir: Path | None = None) -> dict[str, Any]:
    """Commit and dirty state of the repo; writes ``code.patch`` into run_dir if dirty."""

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout

    try:
        state = {"commit": git("rev-parse", "HEAD").strip()}
        patch = git("diff", "HEAD")
        untracked = git("ls-files", "--others", "--exclude-standard").split()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None}
    state["dirty"] = bool(patch or untracked)
    if untracked:
        state["untracked"] = untracked
    if patch and run_dir is not None:
        (Path(run_dir) / "code.patch").write_text(patch)
    return state


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out |= flatten(v, key + ".") if isinstance(v, dict) else {key: v}
    return out


def config_diff(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Dotted keys whose values differ, ignoring IGNORED_KEYS."""
    import yaml

    # Round-trip through YAML so tuples/lists and float spellings compare equal.
    a, b = ({**ADDED_KEYS, **flatten(yaml.safe_load(yaml.safe_dump(d)))} for d in (old, new))
    return sorted(k for k in a.keys() | b.keys() if k not in IGNORED_KEYS and a.get(k) != b.get(k))


def saved_config(run_dir: Path) -> dict[str, Any] | None:
    import yaml

    f = Path(run_dir) / CONFIG
    return yaml.safe_load(f.read_text()) if f.exists() else None


def slurm_job() -> str | None:
    return os.environ.get("SLURM_JOB_ID")
