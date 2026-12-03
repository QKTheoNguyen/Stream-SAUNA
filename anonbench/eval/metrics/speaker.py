"""Privacy (speaker linkage) and target-speaker similarity.

``asv``  DAST attacker embeddings (VPC 2026, anonbench.eval.dast), vpc protocol:
  SECS-DAST(-src)  cosine(converted, target reference) / (converted, source), test trials
  EER-ignorant     converted test trials vs. profiles from clean test enrollment
  EER-lazy         same, enrollment converted by the same system
  ALID, PDR, LID+, LID_max (and NDR, LID- in scores.json)
                   Local Information Disclosure, lazy-informed attacker,
                   calibrated on dev (anonbench.eval.metrics.privacy)
  The "source" row is the unconverted audio: clean trials vs. clean enrollment.

``secs`` Resemblyzer SECS-Res(-src), as in the StarVC paper (optional).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from anonbench.eval.metrics import MIN_SECONDS, Context, free_gpu
from anonbench.eval.metrics.privacy import asv_eer, lid_metrics

TRIALS = {"vpc": {"role": "trial", "split": "test"}, "emo": {}}


def _ref_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pseudo-items whose "source" is each distinct target reference (for the source-side cache)."""
    refs = {(it["reference"]["pack"], it["reference"]["utt"]) for it in items}
    return [{"id": f"ref:{p}:{u}", "source": {"pack": p, "utt": u}} for p, u in sorted(refs)]


def _ref_key(item: dict[str, Any]) -> str:
    return f"ref:{item['reference']['pack']}:{item['reference']['utt']}"


def _guard(fn, sr: int, dim: int):
    return lambda w: fn(w) if len(w) >= MIN_SECONDS * sr else np.zeros(dim, np.float32)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n > 0 else 0.0


def asv(ctx: Context) -> dict[str, dict[str, Any]]:
    from anonbench.eval.dast import DEFAULT_PRESET, DASTScorer

    preset = ctx.options.get("dast_preset") or DEFAULT_PRESET
    model = DASTScorer(ctx.device, preset)
    sr = model.SAMPLE_RATE
    embed = _guard(lambda w: model.embed(w, sr), sr, model.output_dim)
    key = f"dast-{preset}"
    items = ctx.items()
    trials = ctx.items(**TRIALS[ctx.protocol])
    refs = ctx.cached_arrays(None, key, _ref_items(trials), sr, embed)
    src = ctx.cached_arrays(None, key, items, sr, embed)

    def by(embs, split, role):
        sel = ctx.items(role=role, split=split)
        return [embs[it["id"]] for it in sel], [it["speaker"] for it in sel], sel

    has_enroll = bool(ctx.items(role="enroll", split="test"))
    has_dev = bool(ctx.items(role="trial", split="dev"))
    out: dict[str, dict[str, Any]] = {}
    for row, owner in ctx.owners():
        if owner is None:
            emb = src
        else:
            done = [it for it in items if it["id"] in owner.rows]
            emb = ctx.cached_arrays(owner, key, done, sr, embed)
        r: dict[str, Any] = {}
        t_emb, t_spk, t_items = by(emb, "test", "trial") if has_enroll else ([emb[it["id"]] for it in trials], None, trials)
        r["SECS-DAST"] = float(np.mean([_cos(e, refs[_ref_key(it)]) for e, it in zip(t_emb, t_items)]))
        if owner is not None:
            r["SECS-DAST-src"] = float(np.mean([_cos(e, src[it["id"]]) for e, it in zip(t_emb, t_items)]))
        for e, it in zip(t_emb, t_items):
            ctx.record(row, it["id"], secs_dast=_cos(e, refs[_ref_key(it)]))
        if has_enroll:
            ce, cs, _ = by(src, "test", "enroll")
            r["EER-ignorant"] = asv_eer(t_emb, t_spk, ce, cs)
            enroll_done = all(it["id"] in emb for it in ctx.items(role="enroll"))
            if owner is not None and enroll_done:
                le, ls, _ = by(emb, "test", "enroll")
                r["EER-lazy"] = asv_eer(t_emb, t_spk, le, ls)
            if has_dev and enroll_done and all(it["id"] in emb for it in items):
                splits = {}
                for split in ("dev", "test"):
                    e_emb, e_spk, _ = by(emb, split, "enroll")
                    tr_emb, tr_spk, _ = by(emb, split, "trial")
                    splits[split] = {"enroll": e_emb, "enroll_spk": e_spk, "trial": tr_emb, "trial_spk": tr_spk}
                lid, per_trial = lid_metrics(splits)
                r.update(lid)
                for it, v in zip(t_items, per_trial):
                    ctx.record(row, it["id"], lid=float(v))
        out[row] = r
        print(f"[asv] {row}: " + ", ".join(f"{k} {v:.4f}" for k, v in r.items() if isinstance(v, float)), flush=True)
    del model
    free_gpu()
    return out


def secs(ctx: Context) -> dict[str, dict[str, Any]]:
    from resemblyzer import VoiceEncoder, preprocess_wav

    sr = 16000
    enc = VoiceEncoder(device=ctx.device, verbose=False)
    embed = _guard(lambda w: enc.embed_utterance(preprocess_wav(w, source_sr=sr)), sr, 256)
    trials = ctx.items(**TRIALS[ctx.protocol])
    refs = ctx.cached_arrays(None, "resemblyzer", _ref_items(trials), sr, embed)
    src = ctx.cached_arrays(None, "resemblyzer", trials, sr, embed)
    out: dict[str, dict[str, Any]] = {}
    for row, owner in ctx.owners():
        emb = src if owner is None else ctx.cached_arrays(owner, "resemblyzer", trials, sr, embed)
        r = {"SECS-Res": float(np.mean([_cos(emb[it["id"]], refs[_ref_key(it)]) for it in trials]))}
        if owner is not None:
            r["SECS-Res-src"] = float(np.mean([_cos(emb[it["id"]], src[it["id"]]) for it in trials]))
        out[row] = r
    del enc
    free_gpu()
    return out
