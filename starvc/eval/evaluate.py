"""Objective evaluation as in the paper (Sec. 3.2) on a packed test set.

    python -m starvc.eval.evaluate --export runs/stage3_joint/export \
        --pack packs/test_clean --out eval/stage3

200 source / 200 target utterances from distinct speakers (fixed by --seed and
saved to pairs.json). Metrics:
  WER / CER         Whisper-large-v3 transcript of the converted audio vs. reference text
  WER-Text/CER-Text StarVC's own generated text vs. reference text
  SECS-Res          Resemblyzer cosine(converted, target); SECS-Res-src: (converted, source)
  SECS-DAST         Same with the DAST attacker ASV (VPC 2026, starvc.eval.dast; --dast-preset)
The same metrics on the unconverted source audio are reported as "source".
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from starvc.data.packed import PackedCorpus
from starvc.eval.dast import DEFAULT_PRESET, PRESETS, DASTScorer
from starvc.inference import StarVC


def select_pairs(corpus: PackedCorpus, n: int, seed: int, min_s: float, max_s: float) -> list[tuple[int, int]]:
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


class Scorer:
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-pairs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-seconds", type=float, default=2.0)
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--no-audio", action="store_true", help="do not save converted audio")
    p.add_argument("--dast-preset", default=DEFAULT_PRESET, choices=sorted(PRESETS))
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = PackedCorpus(a.pack)
    sr = corpus.sample_rate
    pairs = select_pairs(corpus, a.num_pairs, a.seed, a.min_seconds, a.max_seconds)
    (out / "pairs.json").write_text(json.dumps([[corpus.rows[s]["id"], corpus.rows[t]["id"]] for s, t in pairs], indent=0))

    vc = StarVC.from_pretrained(a.export, device)
    assert sr == vc.SAMPLE_RATE
    converted, texts = [], []
    for b in range(0, len(pairs), a.batch_size):
        chunk = pairs[b : b + a.batch_size]
        sources = [torch.from_numpy(corpus.audio(s)) for s, _ in chunk]
        targets = [vc.speaker_embedding(torch.from_numpy(corpus.audio(t))) for _, t in chunk]
        for wav, text in vc.convert_batch(sources, targets, seed=a.seed + b):
            converted.append(wav.numpy())
            texts.append(text)
        print(f"converted {len(converted)}/{len(pairs)}", flush=True)

    if not a.no_audio:
        import soundfile as sf

        (out / "audio").mkdir(exist_ok=True)
        for (s, t), wav in zip(pairs, converted):
            sf.write(out / "audio" / f"{corpus.rows[s]['id']}__to__{corpus.rows[t]['speaker']}.flac", wav, sr)

    del vc
    torch.cuda.empty_cache()
    scorer = Scorer(device)
    refs = [corpus.rows[s]["text"] for s, _ in pairs]
    src_audio = [corpus.audio(s) for s, _ in pairs]
    tgt_emb = [scorer.embed(corpus.audio(t), sr) for _, t in pairs]
    src_emb = [scorer.embed(w, sr) for w in src_audio]
    conv_emb = [scorer.embed(w, sr) if len(w) > sr // 2 else np.zeros_like(tgt_emb[0]) for w in converted]
    asr_conv = scorer.transcribe(converted, sr, a.batch_size)
    asr_src = scorer.transcribe(src_audio, sr, a.batch_size)
    normalize = scorer.normalize
    del scorer  # free Whisper before loading WavLM-Large
    torch.cuda.empty_cache()

    dast = DASTScorer(device, a.dast_preset)
    tgt_dast = [dast.embed(corpus.audio(t), sr) for _, t in pairs]
    src_dast = [dast.embed(w, sr) for w in src_audio]
    conv_dast = [dast.embed(w, sr) if len(w) > sr // 2 else np.zeros_like(tgt_dast[0]) for w in converted]

    wer, cer = error_rates(refs, asr_conv, normalize)
    wer_t, cer_t = error_rates(refs, texts, normalize)
    wer_s, cer_s = error_rates(refs, asr_src, normalize)
    summary = {
        "starvc": {
            "SECS-Res": float(np.mean([c @ t for c, t in zip(conv_emb, tgt_emb)])),
            "SECS-Res-src": float(np.mean([c @ s for c, s in zip(conv_emb, src_emb)])),
            "SECS-DAST": float(np.mean([c @ t for c, t in zip(conv_dast, tgt_dast)])),
            "SECS-DAST-src": float(np.mean([c @ s for c, s in zip(conv_dast, src_dast)])),
            "WER": wer, "CER": cer, "WER-Text": wer_t, "CER-Text": cer_t,
        },
        "source": {
            "SECS-Res": float(np.mean([s @ t for s, t in zip(src_emb, tgt_emb)])),
            "SECS-DAST": float(np.mean([s @ t for s, t in zip(src_dast, tgt_dast)])),
            "WER": wer_s, "CER": cer_s,
        },
        "num_pairs": len(pairs), "export": str(a.export), "pack": str(a.pack), "seed": a.seed, "dast_preset": a.dast_preset,
    }
    with open(out / "results.jsonl", "w") as f:
        for i, (s, t) in enumerate(pairs):
            f.write(json.dumps({
                "source": corpus.rows[s]["id"], "target": corpus.rows[t]["id"], "ref": refs[i],
                "text": texts[i], "asr": asr_conv[i], "secs": float(conv_emb[i] @ tgt_emb[i]), "secs_dast": float(conv_dast[i] @ tgt_dast[i]),
                "seconds_in": len(src_audio[i]) / sr, "seconds_out": len(converted[i]) / sr,
            }) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
