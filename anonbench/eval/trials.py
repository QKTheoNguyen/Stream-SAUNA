"""Shared evaluation trials: which utterance is converted towards which reference.

    python -m anonbench.eval.trials --out $STARVC_DATA/eval/trials \
        --vpc-lists $STARVC_DATA/eval/lists/vpc2024 \
        --dev-pack $STARVC_DATA/packs/ls_dev_clean --test-pack $STARVC_DATA/packs/ls_test_clean \
        --emo-pack $STARVC_DATA/packs/iemocap --pool-pack $STARVC_DATA/packs/train_clean_360

Writes one JSON file per protocol. Every system (StarVC, baselines) converts
exactly these items, so all result rows share their inputs.

  vpc.json  Privacy + intelligibility, Voice Privacy Challenge 2024 lists:
            LibriSpeech dev-clean and test-clean, enrollment and trial
            utterances (``--vpc-lists``: {dev,test}_{enrolls,trials}.csv with
            utterance_id, speaker_id; e.g. data/shared of the LID repository).
            The dev split calibrates LID; EER and LID are reported on test.
  emo.json  Emotion + intelligibility: IEMOCAP, 4 classes (all sessions).

Every item is converted towards one clip of a fixed list of training speakers
(VPC practice: evaluation speakers are never targets), drawn per utterance.

Item fields: id, role ("trial" | "enroll"), split ("dev" | "test"),
source {pack, utt}, speaker (source speaker), text, reference {pack, utt},
and for emo: emotion, vad.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from anonbench.data.packed import PackedCorpus

PROTOCOLS = ("vpc", "emo")
SPLITS = ("dev", "test")


def select_pool(corpus: PackedCorpus, n_speakers: int, seed: int, min_s: float, max_s: float) -> list[int]:
    """One reference clip per speaker for ``n_speakers`` training speakers."""
    sr = corpus.sample_rate
    by_spk: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(corpus.rows):
        if min_s * sr <= r["num_samples"] <= max_s * sr:
            by_spk[r["speaker"]].append(i)
    rng = random.Random(seed)
    speakers = sorted(by_spk)
    if len(speakers) < n_speakers:
        raise ValueError(f"only {len(speakers)} pool speakers with clips in [{min_s}, {max_s}] s")
    return [rng.choice(by_spk[s]) for s in sorted(rng.sample(speakers, n_speakers))]


def read_vpc_lists(lists_dir: str | Path) -> dict[str, dict[str, list[str]]]:
    """{split: {"enroll": [utt], "trial": [utt]}} from {split}_{enrolls,trials}.csv."""
    out: dict[str, dict[str, list[str]]] = {}
    for split in SPLITS:
        out[split] = {}
        for role, name in (("enroll", "enrolls"), ("trial", "trials")):
            with open(Path(lists_dir) / f"{split}_{name}.csv") as f:
                out[split][role] = [r["utterance_id"] for r in csv.DictReader(f)]
    return out


def _item(corpus: PackedCorpus, row: int, *, pack: str, role: str, split: str, ref: tuple[str, str], **extra: Any) -> dict[str, Any]:
    r = corpus.rows[row]
    return {
        "id": r["id"], "role": role, "split": split,
        "source": {"pack": pack, "utt": r["id"]},
        "speaker": r["speaker"], "text": r["text"],
        "reference": {"pack": ref[0], "utt": ref[1]},
        **extra,
    }


def _header(packs: dict[str, PackedCorpus], **kw: Any) -> dict[str, Any]:
    return {"packs": {k: str(c.root) for k, c in packs.items()}, **kw}


def build_vpc(
    dev: PackedCorpus, test: PackedCorpus, pool: PackedCorpus, lists: dict[str, dict[str, list[str]]],
    *, pool_speakers: int = 100, seed: int = 0, min_seconds: float = 2.0, max_seconds: float = 15.0,
) -> dict[str, Any]:
    pool_rows = select_pool(pool, pool_speakers, seed, min_seconds, max_seconds)
    rng = random.Random(seed + 1)
    items = []
    for split, corpus in (("dev", dev), ("test", test)):
        index = {r["id"]: i for i, r in enumerate(corpus.rows)}
        for role in ("trial", "enroll"):
            missing = [u for u in lists[split][role] if u not in index]
            if missing:
                raise ValueError(f"{split} {role}: {len(missing)} utterances not in {corpus.root} (e.g. {missing[0]})")
            for u in lists[split][role]:
                ref = pool.rows[rng.choice(pool_rows)]["id"]
                items.append(_item(corpus, index[u], pack=split, role=role, split=split, ref=("pool", ref)))
    return {"protocol": "vpc", **_header({"dev": dev, "test": test, "pool": pool}, seed=seed, pool_speakers=pool_speakers,
                                          seconds=[min_seconds, max_seconds]), "items": items}


def build_emo(
    emo: PackedCorpus, pool: PackedCorpus,
    *, pool_speakers: int = 100, seed: int = 0, min_seconds: float = 2.0, max_seconds: float = 15.0,
    sessions: Iterable[str] | None = None,
) -> dict[str, Any]:
    pool_rows = select_pool(pool, pool_speakers, seed, min_seconds, max_seconds)
    rng = random.Random(seed + 2)
    keep = set(sessions) if sessions else None
    items = []
    for i, r in enumerate(emo.rows):
        if keep is not None and r["session"] not in keep:
            continue
        ref = pool.rows[rng.choice(pool_rows)]["id"]
        items.append(_item(emo, i, pack="emo", role="trial", split="test", ref=("pool", ref), emotion=r["emotion"], vad=r["vad"]))
    return {"protocol": "emo", **_header({"emo": emo, "pool": pool}, seed=seed, pool_speakers=pool_speakers,
                                          seconds=[min_seconds, max_seconds], sessions=sorted(keep) if keep else "all"),
            "items": items}


def load_trials(path: str | Path) -> dict[str, Any]:
    trials = json.loads(Path(path).read_text())
    if trials.get("protocol") not in PROTOCOLS:
        raise ValueError(f"{path}: protocol {trials.get('protocol')!r} is not one of {PROTOCOLS}; rebuild with anonbench.eval.trials")
    ids = [it["id"] for it in trials["items"]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate item ids")
    return trials


class TrialAudio:
    """Audio lookup for the items of a trials file (packs opened lazily).

    ``source`` / ``reference`` return mono float32 at ``sr`` (resampled from the
    pack's rate), or at the pack's own rate when ``sr`` is None."""

    def __init__(self, trials: dict[str, Any]):
        self.paths = trials["packs"]
        self._packs: dict[str, PackedCorpus] = {}
        self._index: dict[str, dict[str, int]] = {}

    def pack(self, name: str) -> PackedCorpus:
        if name not in self._packs:
            corpus = PackedCorpus(self.paths[name])
            self._packs[name] = corpus
            self._index[name] = {r["id"]: i for i, r in enumerate(corpus.rows)}
        return self._packs[name]

    def audio(self, pack: str, utt: str, sr: int | None = None) -> np.ndarray:
        corpus = self.pack(pack)
        wav = corpus.audio(self._index[pack][utt])
        wav = wav.reshape(-1) if wav.ndim == 1 else wav.mean(1)
        if sr is not None and sr != corpus.sample_rate:
            from anonbench.eval.protocol import resample

            wav = resample(wav, corpus.sample_rate, sr)
        return np.asarray(wav, dtype=np.float32)

    def source(self, item: dict[str, Any], sr: int | None = None) -> np.ndarray:
        return self.audio(item["source"]["pack"], item["source"]["utt"], sr)

    def reference(self, item: dict[str, Any], sr: int | None = None) -> np.ndarray:
        return self.audio(item["reference"]["pack"], item["reference"]["utt"], sr)

    def speaker(self, pack: str, utt: str) -> str:
        corpus = self.pack(pack)
        return corpus.rows[self._index[pack][utt]]["speaker"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--pool-pack", required=True, help="training speakers used as targets")
    p.add_argument("--vpc-lists", help="directory with {dev,test}_{enrolls,trials}.csv")
    p.add_argument("--dev-pack", help="LibriSpeech dev-clean pack")
    p.add_argument("--test-pack", help="LibriSpeech test-clean pack")
    p.add_argument("--emo-pack", help="IEMOCAP pack")
    p.add_argument("--emo-sessions", nargs="+", default=None, help="IEMOCAP sessions to keep, e.g. Ses05 (default: all)")
    p.add_argument("--pool-speakers", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-seconds", type=float, default=2.0, help="pool reference clip length")
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--force", action="store_true", help="overwrite existing trial files")
    a = p.parse_args()

    pool = PackedCorpus(a.pool_pack)
    kw = dict(pool_speakers=a.pool_speakers, seed=a.seed, min_seconds=a.min_seconds, max_seconds=a.max_seconds)
    trials: dict[str, dict[str, Any]] = {}
    if a.vpc_lists:
        if not (a.dev_pack and a.test_pack):
            raise SystemExit("--vpc-lists needs --dev-pack and --test-pack")
        trials["vpc"] = build_vpc(PackedCorpus(a.dev_pack), PackedCorpus(a.test_pack), pool, read_vpc_lists(a.vpc_lists), **kw)
    if a.emo_pack:
        trials["emo"] = build_emo(PackedCorpus(a.emo_pack), pool, sessions=a.emo_sessions, **kw)
    if not trials:
        raise SystemExit("nothing to build: pass --vpc-lists (with --dev-pack/--test-pack) and/or --emo-pack")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in trials.items():
        path = out / f"{name}.json"
        if path.exists() and not a.force:
            raise SystemExit(f"{path} exists; trials are fixed once written (use --force to rebuild)")
        path.write_text(json.dumps(t, indent=1))
        counts: dict[str, int] = defaultdict(int)
        for it in t["items"]:
            counts[f"{it['split']}/{it['role']}"] += 1
        print(f"{path}: {dict(counts)}")


if __name__ == "__main__":
    main()
