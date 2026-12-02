"""Shared evaluation trials: which utterance is converted towards which reference.

    python -m starvc.eval.trials --test-pack $STARVC_DATA/packs/test_clean \
        --pool-pack $STARVC_DATA/packs/train_clean_360 --out eval/trials

Writes one JSON file per protocol. Every system (StarVC, baselines) converts
exactly these items, so all result rows share their inputs.

  vc.json    VC-style: the 200 source/target pairs of the paper evaluation
             (same selection as before, so older numbers stay comparable);
             the reference is a test_clean utterance of another speaker.
  pool.json  Anonymization-style: the same 200 sources, each converted towards
             one clip of a fixed list of training speakers (VPC practice: test
             speakers are never targets).

Both files also hold ``enroll`` items: a few held-out utterances per test
speaker, converted like the trials, for the lazy-informed ASV attacker. The
ignorant attacker uses the same enrollment utterances unconverted.

Item fields: id, role ("trial" | "enroll"), source (utterance id in the test
pack), speaker (source speaker), text, reference {pack: "test" | "pool", utt}.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from starvc.data.packed import PackedCorpus

PROTOCOLS = ("vc", "pool")


def select_pairs(corpus: PackedCorpus, n: int, seed: int, min_s: float, max_s: float) -> list[tuple[int, int]]:
    """(source, target) row pairs from distinct speakers. Unchanged from the first evaluation."""
    sr = corpus.sample_rate
    ok = [i for i, r in enumerate(corpus.rows) if min_s * sr <= r["num_samples"] <= max_s * sr]
    rng = random.Random(seed)
    rng.shuffle(ok)
    sources, pool = ok[:n], ok[n:]
    pairs = []
    for s in sources:
        j = next(k for k, t in enumerate(pool) if corpus.rows[t]["speaker"] != corpus.rows[s]["speaker"])
        pairs.append((s, pool.pop(j)))
    return pairs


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


def select_enroll(
    corpus: PackedCorpus, exclude: set[int], per_speaker: int, seed: int, min_s: float, max_s: float,
    required: set[str] = frozenset(),
) -> list[int]:
    """``per_speaker`` utterances per test speaker, disjoint from ``exclude``.

    Speakers with too few candidates are left out (they would only add
    non-target models), unless they are in ``required`` (trial speakers)."""
    sr = corpus.sample_rate
    by_spk: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(corpus.rows):
        if i not in exclude and min_s * sr <= r["num_samples"] <= max_s * sr:
            by_spk[r["speaker"]].append(i)
    rng = random.Random(seed)
    out = []
    for spk in sorted(by_spk):
        rows = by_spk[spk]
        if len(rows) >= per_speaker:
            out += sorted(rng.sample(rows, per_speaker))
    enrolled = {corpus.rows[i]["speaker"] for i in out}
    if required - enrolled:
        raise ValueError(f"trial speakers without {per_speaker} enrollment candidates: {sorted(required - enrolled)}")
    return out


def _item(corpus: PackedCorpus, role: str, src: int, ref_pack: str, ref_utt: str) -> dict[str, Any]:
    row = corpus.rows[src]
    return {
        "id": f"{row['id']}__{ref_pack}_{ref_utt}",
        "role": role,
        "source": row["id"],
        "speaker": row["speaker"],
        "text": row["text"],
        "reference": {"pack": ref_pack, "utt": ref_utt},
    }


def build_trials(
    test: PackedCorpus,
    pool: PackedCorpus,
    *,
    num_pairs: int = 200,
    pool_speakers: int = 100,
    enroll_per_speaker: int = 5,
    seed: int = 0,
    min_seconds: float = 2.0,
    max_seconds: float = 15.0,
) -> dict[str, dict[str, Any]]:
    pairs = select_pairs(test, num_pairs, seed, min_seconds, max_seconds)
    used = {s for s, _ in pairs} | {t for _, t in pairs}
    enroll = select_enroll(test, used, enroll_per_speaker, seed, min_seconds, max_seconds,
                           required={test.rows[s]["speaker"] for s, _ in pairs})
    pool_rows = select_pool(pool, pool_speakers, seed, min_seconds, max_seconds)
    rng = random.Random(seed + 1)

    # VC-style: paper pairs; enrollment goes to a random paper target of another speaker.
    vc_refs = [t for _, t in pairs]
    vc = [_item(test, "trial", s, "test", test.rows[t]["id"]) for s, t in pairs]
    for e in enroll:
        spk = test.rows[e]["speaker"]
        t = rng.choice([t for t in vc_refs if test.rows[t]["speaker"] != spk])
        vc.append(_item(test, "enroll", e, "test", test.rows[t]["id"]))

    # Anonymization-style: every source and enrollment utterance gets a random pool clip.
    pl = [_item(test, "trial", s, "pool", pool.rows[rng.choice(pool_rows)]["id"]) for s, _ in pairs]
    pl += [_item(test, "enroll", e, "pool", pool.rows[rng.choice(pool_rows)]["id"]) for e in enroll]

    header = {
        "packs": {"test": str(test.root), "pool": str(pool.root)},
        "seed": seed,
        "num_pairs": num_pairs,
        "pool_speakers": pool_speakers,
        "enroll_per_speaker": enroll_per_speaker,
        "seconds": [min_seconds, max_seconds],
    }
    return {"vc": {"protocol": "vc", **header, "items": vc}, "pool": {"protocol": "pool", **header, "items": pl}}


def load_trials(path: str | Path) -> dict[str, Any]:
    trials = json.loads(Path(path).read_text())
    ids = [it["id"] for it in trials["items"]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate item ids")
    return trials


class TrialAudio:
    """Audio lookup for the items of a trials file (packs opened lazily)."""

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

    @property
    def sample_rate(self) -> int:
        return self.pack("test").sample_rate

    def audio(self, pack: str, utt: str):
        corpus = self.pack(pack)
        return corpus.audio(self._index[pack][utt])

    def source(self, item: dict[str, Any]):
        return self.audio("test", item["source"])

    def reference(self, item: dict[str, Any]):
        return self.audio(item["reference"]["pack"], item["reference"]["utt"])

    def speaker(self, pack: str, utt: str) -> str:
        corpus = self.pack(pack)
        return corpus.rows[self._index[pack][utt]]["speaker"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-pack", required=True)
    p.add_argument("--pool-pack", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-pairs", type=int, default=200)
    p.add_argument("--pool-speakers", type=int, default=100)
    p.add_argument("--enroll-per-speaker", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-seconds", type=float, default=2.0)
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--force", action="store_true", help="overwrite existing trial files")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    trials = build_trials(
        PackedCorpus(a.test_pack), PackedCorpus(a.pool_pack),
        num_pairs=a.num_pairs, pool_speakers=a.pool_speakers, enroll_per_speaker=a.enroll_per_speaker,
        seed=a.seed, min_seconds=a.min_seconds, max_seconds=a.max_seconds,
    )
    for name, t in trials.items():
        path = out / f"{name}.json"
        if path.exists() and not a.force:
            raise SystemExit(f"{path} exists; trials are fixed once written (use --force to rebuild)")
        path.write_text(json.dumps(t, indent=1))
        roles = defaultdict(int)
        for it in t["items"]:
            roles[it["role"]] += 1
        print(f"{path}: {dict(roles)}")


if __name__ == "__main__":
    main()
