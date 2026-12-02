"""System-agnostic generation step: trials file in, audio + manifest out.

Any system that can convert one utterance towards a reference clip plugs in by
implementing ``Converter`` (see ``starvc.eval.generate`` for StarVC and
``baselines/streamvoiceanon`` for StreamVoiceAnon). Only light dependencies
(numpy, soundfile, torch for resampling) so baseline venvs can import it.

Output directory layout (read by ``starvc.eval.score``)::

    <out>/system.json       system name, protocol, trials path, causal flag,
                            algorithmic latency, batch size, free-form config
    <out>/manifest.jsonl    one row per trial item: id, role, wav, sample_rate,
                            seconds_in, seconds_out, gen_seconds, text (or null)
    <out>/audio/<id>.flac   converted audio at the system's sample rate
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from starvc.eval.trials import TrialAudio, load_trials


class Converter(Protocol):
    SAMPLE_RATE: int

    def convert_items(
        self, sources: Sequence[np.ndarray], references: Sequence[np.ndarray], ids: Sequence[str]
    ) -> list[tuple[np.ndarray, str | None]]:
        """Mono float32 sources/references at SAMPLE_RATE -> (waveform, generated text or None).

        ``ids`` are stable item ids; use them to seed sampling per utterance.
        """
        ...


def resample(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(wav, dtype=np.float32)
    import torch
    import torchaudio.functional as AF

    return AF.resample(torch.from_numpy(np.asarray(wav, dtype=np.float32)), sr_in, sr_out).numpy()


def _device_name() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _done_ids(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    with open(manifest) as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def run_generation(
    converter: Converter,
    trials_path: str | Path,
    out_dir: str | Path,
    *,
    system: str,
    causal: bool,
    latency_ms: float | None,
    batch_size: int = 1,
    config: dict[str, Any] | None = None,
    roles: Sequence[str] = ("trial", "enroll"),
    limit: int | None = None,
) -> Path:
    """Convert every item of the trials file; resumes from an existing manifest."""
    import soundfile as sf

    trials = load_trials(trials_path)
    out = Path(out_dir)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    meta = {
        "system": system,
        "protocol": trials["protocol"],
        "trials": str(Path(trials_path).resolve()),
        "causal": causal,
        "algorithmic_latency_ms": latency_ms,
        "batch_size": batch_size,
        "sample_rate": converter.SAMPLE_RATE,
        "device": _device_name(),  # RTF is only comparable on the same GPU type
        "config": config or {},
    }
    meta_path = out / "system.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if {k: old.get(k) for k in meta} != meta:
            raise SystemExit(f"{out} holds output of a different setup; use a new --out directory")
    meta_path.write_text(json.dumps(meta, indent=1))

    manifest = out / "manifest.jsonl"
    done = _done_ids(manifest)
    items = [it for it in trials["items"] if it["role"] in roles and it["id"] not in done]
    if limit is not None:
        items = items[:limit]
    audio = TrialAudio(trials)
    sr_in, sr = audio.sample_rate, converter.SAMPLE_RATE
    print(f"{system} / {trials['protocol']}: {len(done)} done, {len(items)} to convert", flush=True)

    if items:
        # One untimed conversion first, so CUDA/cuDNN/compile warm-up stays out of gen_seconds.
        it = items[0]
        converter.convert_items([resample(audio.source(it), sr_in, sr)], [resample(audio.reference(it), sr_in, sr)], [it["id"]])

    with open(manifest, "a") as f:
        for b in range(0, len(items), batch_size):
            chunk = items[b : b + batch_size]
            sources = [resample(audio.source(it), sr_in, sr) for it in chunk]
            refs = [resample(audio.reference(it), sr_in, sr) for it in chunk]
            t0 = time.perf_counter()
            outs = converter.convert_items(sources, refs, [it["id"] for it in chunk])
            per_item = (time.perf_counter() - t0) / len(chunk)
            for it, src, (wav, text) in zip(chunk, sources, outs):
                wav = np.asarray(wav, dtype=np.float32).reshape(-1)
                rel = f"audio/{it['id']}.flac"
                sf.write(out / rel, wav, sr)
                f.write(json.dumps({
                    "id": it["id"], "role": it["role"], "wav": rel, "sample_rate": sr,
                    "seconds_in": len(src) / sr, "seconds_out": len(wav) / sr,
                    "gen_seconds": per_item, "text": text,
                }) + "\n")
            f.flush()
            print(f"converted {b + len(chunk)}/{len(items)}", flush=True)
    return out


def load_outputs(out_dir: str | Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """(system.json, {item id: manifest row})."""
    out = Path(out_dir)
    meta = json.loads((out / "system.json").read_text())
    rows = {}
    with open(out / "manifest.jsonl") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    return meta, rows
