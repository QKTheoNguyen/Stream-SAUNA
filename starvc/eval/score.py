"""Scoring step: metrics for any generation output (starvc.eval.protocol format).

    python -m starvc.eval.score --trials eval/trials/pool.json \
        --runs eval/starvc-exp007/pool eval/sva-pretrained/pool eval/sva-librittsr/pool \
        --table eval/pool.md

All runs must come from the given trials file. Source-side work (reference and
source embeddings, source transcripts) is done once for all runs. Metrics on the
``trial`` items:

  WER / CER          Whisper-large-v3 transcript of the converted audio vs. reference text
  WER-Text/CER-Text  the system's own generated text (StarVC), when present
  SECS-Res(-src)     Resemblyzer cosine(converted, reference) / (converted, source)
  SECS-DAST(-src)    the same with the DAST attacker ASV (VPC 2026, starvc.eval.dast)
  EER-ignorant       DAST EER, converted trials vs. speaker models from clean enrollment
  EER-lazy           DAST EER, enrollment converted by the same system (lazy-informed);
                     needs the ``enroll`` items in the run
  RTF                sum(gen_seconds) / sum(seconds_in) over all converted items
  latency_ms         algorithmic latency declared by the generator (null = offline)

The row "source" scores the unconverted source audio (EER: clean vs. clean).
Each run directory gets ``scores.json`` (summary) and ``scores_items.jsonl``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from starvc.eval.protocol import load_outputs
from starvc.eval.trials import TrialAudio, load_trials

COLUMNS = ["WER", "CER", "WER-Text", "SECS-Res", "SECS-Res-src", "SECS-DAST", "SECS-DAST-src", "EER-ignorant", "EER-lazy", "RTF", "latency_ms"]


class Scorer:
    """Whisper ASR + Resemblyzer speaker similarity."""

    def __init__(self, device: str, asr_model: str = "openai/whisper-large-v3"):
        from resemblyzer import VoiceEncoder
        from transformers import pipeline

        self.asr = pipeline("automatic-speech-recognition", model=asr_model, device=device, torch_dtype=torch.float16 if device != "cpu" else torch.float32)
        self.normalize = self.asr.tokenizer.normalize
        self.spk = VoiceEncoder(device=device, verbose=False)

    def transcribe(self, wavs: list[np.ndarray], sr: int, batch_size: int = 16) -> list[str]:
        import torchaudio.functional as AF

        # Empty outputs (the model can stop at once) score as an empty transcript.
        keep = [i for i, w in enumerate(wavs) if len(w) > 0]
        inputs = [{"raw": AF.resample(torch.from_numpy(wavs[i]), sr, 16000).numpy(), "sampling_rate": 16000} for i in keep]
        out = self.asr(inputs, batch_size=batch_size, generate_kwargs={"language": "en", "task": "transcribe"}) if inputs else []
        texts = [""] * len(wavs)
        for i, o in zip(keep, out):
            texts[i] = o["text"]
        return texts

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        from resemblyzer import preprocess_wav

        return self.spk.embed_utterance(preprocess_wav(wav, source_sr=sr))


def error_rates(refs: list[str], hyps: list[str], normalize) -> tuple[float, float]:
    import jiwer

    r = [normalize(x) for x in refs]
    h = [normalize(x) for x in hyps]
    keep = [i for i, x in enumerate(r) if x.strip()]
    r, h = [r[i] for i in keep], [h[i] for i in keep]
    return jiwer.wer(r, h), jiwer.cer(r, h)


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Equal error rate of a detection task (labels 1 = target trial)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    n_pos, n_neg = labels.sum(), (1 - labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    s, lab = scores[order], labels[order]
    # Accept everything scoring >= threshold, threshold sweeping from +inf down.
    # Only the last position of each run of tied scores is a valid operating point.
    last = np.r_[s[1:] != s[:-1], True]
    fnr = np.concatenate([[1.0], (1 - np.cumsum(lab) / n_pos)[last]])
    fpr = np.concatenate([[0.0], (np.cumsum(1 - lab) / n_neg)[last]])
    i = int(np.argmin(np.abs(fnr - fpr)))
    return float((fnr[i] + fpr[i]) / 2)


def speaker_models(embs: dict[str, np.ndarray], items: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Mean (re-normalized) enrollment embedding per speaker."""
    by_spk: dict[str, list[np.ndarray]] = defaultdict(list)
    for it in items:
        by_spk[it["speaker"]].append(embs[it["id"]])
    out = {}
    for spk, es in by_spk.items():
        m = np.mean(es, axis=0)
        out[spk] = m / (np.linalg.norm(m) + 1e-9)
    return out


def asv_eer(trial_embs: list[np.ndarray], trial_spk: list[str], models: dict[str, np.ndarray]) -> float:
    """Every trial against every enrolled speaker; target = same source speaker."""
    names = sorted(models)
    M = np.stack([models[n] for n in names])
    scores, labels = [], []
    for e, spk in zip(trial_embs, trial_spk):
        scores.append(M @ e)
        labels.append([n == spk for n in names])
    return compute_eer(np.concatenate(scores), np.concatenate(labels).astype(int))


def _load_wav(run_dir: Path, row: dict[str, Any]) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(run_dir / row["wav"], dtype="float32")
    assert sr == row["sample_rate"]
    return wav.reshape(-1) if wav.ndim == 1 else wav.mean(1)


def _embed_or_zero(fn, wav: np.ndarray, sr: int, like: np.ndarray) -> np.ndarray:
    # Outputs shorter than 0.5 s get a zero embedding (cosine 0) instead of an error.
    return fn(wav, sr) if len(wav) > sr // 2 else np.zeros_like(like)


def format_table(rows: dict[str, dict[str, Any]]) -> str:
    def cell(v):
        if v is None:  # only latency_ms is ever None: an offline system
            return "offline"
        if isinstance(v, float):
            return "nan" if np.isnan(v) else f"{v:.3f}"
        return str(v)

    lines = ["| system | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for name, r in rows.items():
        lines.append(f"| {name} | " + " | ".join(cell(r.get(c)) if c in r else "" for c in COLUMNS) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", required=True)
    p.add_argument("--runs", nargs="+", required=True, help="generation output directories")
    p.add_argument("--table", default=None, help="also write a markdown table here")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--asr-model", default="openai/whisper-large-v3")
    p.add_argument("--no-dast", action="store_true", help="skip DAST metrics (SECS-DAST, EER)")
    p.add_argument("--dast-preset", default=None, help="DAST checkpoint preset (default: starvc.eval.dast.DEFAULT_PRESET)")
    a = p.parse_args()
    score_runs(a.trials, a.runs, table_path=a.table, batch_size=a.batch_size, asr_model=a.asr_model,
               dast=not a.no_dast, dast_preset=a.dast_preset)


def score_runs(
    trials: str | Path,
    run_dirs: list[str | Path],
    *,
    table_path: str | Path | None = None,
    batch_size: int = 16,
    asr_model: str = "openai/whisper-large-v3",
    dast: bool = True,
    dast_preset: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Score generation outputs; returns {system or "source": metrics}."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trials_path = Path(trials).resolve()
    trials_path_str = str(trials_path)
    trials = load_trials(trials_path)
    audio = TrialAudio(trials)
    sr0 = audio.sample_rate
    trial_items = [it for it in trials["items"] if it["role"] == "trial"]
    enroll_items = [it for it in trials["items"] if it["role"] == "enroll"]

    runs: dict[str, tuple[Path, dict[str, Any], dict[str, dict[str, Any]]]] = {}
    for d in run_dirs:
        d = Path(d)
        meta, rows = load_outputs(d)
        if meta["protocol"] != trials["protocol"] or Path(meta["trials"]).resolve() != trials_path:
            raise SystemExit(f"{d} was generated from {meta['trials']}, not {trials_path}")
        missing = [it["id"] for it in trial_items if it["id"] not in rows]
        if missing:
            raise SystemExit(f"{d}: {len(missing)} trial items not generated (e.g. {missing[0]})")
        name = meta["system"]
        if name in runs:
            raise SystemExit(f"two runs named {name!r}; pass --system when generating")
        runs[name] = (d, meta, rows)

    refs_text = [it["text"] for it in trial_items]
    ref_keys = sorted({(it["reference"]["pack"], it["reference"]["utt"]) for it in trial_items})

    # ---- Whisper + Resemblyzer ------------------------------------------------
    scorer = Scorer(device, asr_model)
    normalize = scorer.normalize
    src_audio = [audio.source(it) for it in trial_items]
    res_ref = {k: scorer.embed(audio.audio(*k), sr0) for k in ref_keys}
    res_src = [scorer.embed(w, sr0) for w in src_audio]
    asr_src = scorer.transcribe(src_audio, sr0, batch_size)
    del src_audio
    like = res_src[0]
    per_run: dict[str, dict[str, Any]] = {}
    for name, (d, meta, rows) in runs.items():
        wavs = [_load_wav(d, rows[it["id"]]) for it in trial_items]
        sr = meta["sample_rate"]
        per_run[name] = {
            "asr": scorer.transcribe(wavs, sr, batch_size),
            "res": [_embed_or_zero(scorer.embed, w, sr, like) for w in wavs],
        }
        print(f"[whisper/resemblyzer] {name} done", flush=True)
    del scorer
    if device == "cuda":
        torch.cuda.empty_cache()

    # ---- DAST -----------------------------------------------------------------
    dast_src = dast_ref = None
    clean_models: dict[str, np.ndarray] = {}
    if dast:
        from starvc.eval.dast import DEFAULT_PRESET, DASTScorer

        dast_model = DASTScorer(device, dast_preset or DEFAULT_PRESET)
        dast_ref = {k: dast_model.embed(audio.audio(*k), sr0) for k in ref_keys}
        dast_src = [dast_model.embed(audio.source(it), sr0) for it in trial_items]
        clean_enroll = {it["id"]: dast_model.embed(audio.source(it), sr0) for it in enroll_items}
        clean_models = speaker_models(clean_enroll, enroll_items)
        dlike = dast_src[0]
        for name, (d, meta, rows) in runs.items():
            sr = meta["sample_rate"]
            per_run[name]["dast"] = [_embed_or_zero(dast_model.embed, _load_wav(d, rows[it["id"]]), sr, dlike) for it in trial_items]
            if enroll_items and all(it["id"] in rows for it in enroll_items):
                conv_enroll = {
                    it["id"]: _embed_or_zero(dast_model.embed, _load_wav(d, rows[it["id"]]), sr, dlike) for it in enroll_items
                }
                per_run[name]["lazy_models"] = speaker_models(conv_enroll, enroll_items)
            print(f"[dast] {name} done", flush=True)
        del dast_model

    # ---- metrics --------------------------------------------------------------
    trial_spk = [it["speaker"] for it in trial_items]
    rk = [(it["reference"]["pack"], it["reference"]["utt"]) for it in trial_items]
    wer_s, cer_s = error_rates(refs_text, asr_src, normalize)
    source_row: dict[str, Any] = {
        "WER": wer_s, "CER": cer_s,
        "SECS-Res": float(np.mean([s @ res_ref[k] for s, k in zip(res_src, rk)])),
    }
    if dast_src is not None:
        source_row["SECS-DAST"] = float(np.mean([s @ dast_ref[k] for s, k in zip(dast_src, rk)]))
        source_row["EER-ignorant"] = asv_eer(dast_src, trial_spk, clean_models)

    table: dict[str, dict[str, Any]] = {"source": source_row}
    for name, (d, meta, rows) in runs.items():
        r = per_run[name]
        wer, cer = error_rates(refs_text, r["asr"], normalize)
        texts = [rows[it["id"]].get("text") for it in trial_items]
        row: dict[str, Any] = {
            "WER": wer, "CER": cer,
            "SECS-Res": float(np.mean([c @ res_ref[k] for c, k in zip(r["res"], rk)])),
            "SECS-Res-src": float(np.mean([c @ s for c, s in zip(r["res"], res_src)])),
        }
        if all(t is not None for t in texts):
            row["WER-Text"], row["CER-Text"] = error_rates(refs_text, texts, normalize)
        if "dast" in r:
            row["SECS-DAST"] = float(np.mean([c @ dast_ref[k] for c, k in zip(r["dast"], rk)]))
            row["SECS-DAST-src"] = float(np.mean([c @ s for c, s in zip(r["dast"], dast_src)]))
            row["EER-ignorant"] = asv_eer(r["dast"], trial_spk, clean_models)
            if "lazy_models" in r:
                row["EER-lazy"] = asv_eer(r["dast"], trial_spk, r["lazy_models"])
        all_rows = list(rows.values())
        row["RTF"] = sum(x["gen_seconds"] for x in all_rows) / max(sum(x["seconds_in"] for x in all_rows), 1e-9)
        row["latency_ms"] = meta["algorithmic_latency_ms"]
        row["causal"] = meta["causal"]
        row["batch_size"] = meta["batch_size"]
        table[name] = row

        summary = {name: row, "source": source_row, "trials": str(trials_path), "protocol": trials["protocol"],
                   "num_trials": len(trial_items), "num_enroll": len(enroll_items), "dast_preset": dast_preset}
        (d / "scores.json").write_text(json.dumps(summary, indent=1))
        with open(d / "scores_items.jsonl", "w") as f:
            for i, it in enumerate(trial_items):
                rec = {"id": it["id"], "ref": refs_text[i], "text": texts[i], "asr": r["asr"][i],
                       "secs": float(r["res"][i] @ res_ref[rk[i]]),
                       "seconds_in": rows[it["id"]]["seconds_in"], "seconds_out": rows[it["id"]]["seconds_out"]}
                if "dast" in r:
                    rec["secs_dast"] = float(r["dast"][i] @ dast_ref[rk[i]])
                f.write(json.dumps(rec) + "\n")

    md = format_table(table)
    print(md)
    print(json.dumps(table, indent=1))
    if table_path:
        Path(table_path).parent.mkdir(parents=True, exist_ok=True)
        Path(table_path).write_text(f"Protocol: {trials['protocol']} ({trials_path_str})\n\n{md}\n")
    return table


if __name__ == "__main__":
    main()
