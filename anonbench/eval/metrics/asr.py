"""Intelligibility: WER / CER of Whisper transcripts of the audio vs. the reference text.

Scored on every utterance of the evaluation split (vpc: test enrollment +
trials; emo: all). References and hypotheses go through Whisper's English text
normalizer (which also drops bracketed non-speech tags such as IEMOCAP's
[LAUGHTER]); utterances whose normalized reference is empty are skipped.
WER-Text / CER-Text score the system's own generated text (StarVC) when present.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from anonbench.eval.metrics import Context, free_gpu

ITEMS = {"vpc": {"split": "test"}, "emo": {}}


def error_rates(refs: list[str], hyps: list[str], normalize) -> tuple[float, float]:
    import jiwer

    r = [normalize(x) for x in refs]
    h = [normalize(x) for x in hyps]
    keep = [i for i, x in enumerate(r) if x.strip()]
    r, h = [r[i] for i in keep], [h[i] for i in keep]
    return jiwer.wer(r, h), jiwer.cer(r, h)


class Whisper:
    SAMPLE_RATE = 16000

    def __init__(self, device: str, model: str = "openai/whisper-large-v3"):
        import torch
        from transformers import pipeline

        self.model = model
        dtype = torch.float16 if device != "cpu" else torch.float32
        self.pipe = pipeline("automatic-speech-recognition", model=model, device=device, torch_dtype=dtype)
        self.normalize = self.pipe.tokenizer.normalize

    def __call__(self, wavs: list[np.ndarray], batch_size: int = 16) -> list[str]:
        """Clips up to 30 s are batched; longer ones use Whisper's sequential long-form
        decoding one at a time (the pipeline cannot batch the two kinds together)."""
        kw = {"language": "en", "task": "transcribe"}
        limit = 30 * self.SAMPLE_RATE
        texts = [""] * len(wavs)  # an empty output is an empty transcript
        short = [i for i, w in enumerate(wavs) if 0 < len(w) <= limit]
        inputs = [{"raw": wavs[i], "sampling_rate": self.SAMPLE_RATE} for i in short]
        for i, o in zip(short, self.pipe(inputs, batch_size=batch_size, generate_kwargs=kw) if inputs else []):
            texts[i] = o["text"].strip()
        for i, w in enumerate(wavs):
            if len(w) > limit:
                o = self.pipe({"raw": w, "sampling_rate": self.SAMPLE_RATE}, return_timestamps=True, generate_kwargs=kw)
                texts[i] = o["text"].strip()
        return texts


def score(ctx: Context) -> dict[str, dict[str, Any]]:
    model = ctx.options.get("asr_model", "openai/whisper-large-v3")
    bs = ctx.options.get("batch_size", 16)
    items = ctx.items(**ITEMS[ctx.protocol])
    refs = [it["text"] for it in items]
    asr = Whisper(ctx.device, model)
    key = "asr-" + model.replace("/", "_")
    out: dict[str, dict[str, Any]] = {}
    for row, owner in ctx.owners():
        hyp = ctx.cached_texts(owner, key, items, asr.SAMPLE_RATE, lambda w: asr(w, bs))
        hyps = [hyp[it["id"]] for it in items]
        wer, cer = error_rates(refs, hyps, asr.normalize)
        out[row] = {"WER": wer, "CER": cer}
        for it, h in zip(items, hyps):
            ctx.record(row, it["id"], asr=h)
        if owner is not None:
            texts = [owner.rows[it["id"]].get("text") for it in items]
            if all(t is not None for t in texts):
                out[row]["WER-Text"], out[row]["CER-Text"] = error_rates(refs, texts, asr.normalize)
        print(f"[asr] {row}: WER {wer:.4f}", flush=True)
    del asr
    free_gpu()
    return out
