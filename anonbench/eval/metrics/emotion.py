"""Emotion preservation with emotion2vec_plus_large (FunASR; ``pip install -e .[emo]``).

  UAR  unweighted average recall of the 4-class prediction (neutral, happy,
       angry, sad: argmax over those of the model's 9 classes) vs. the gold
       label (IEMOCAP; excited is merged into happy). The "source" row is the
       recognizer on the original audio, i.e. the ceiling.
  MED  mean Euclidean distance between the utterance-level emotion2vec
       embeddings of the original and the converted audio (as quick-convert's
       ``ser_med``); lower = emotion representation better kept.

Note: emotion2vec+ was trained on data that may include IEMOCAP, so the source
UAR is optimistic; compare systems by their drop from the source row.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from anonbench.eval.metrics import MIN_SECONDS, Context, free_gpu

MODEL = "emotion2vec/emotion2vec_plus_large"
CLASSES = ("neutral", "happy", "angry", "sad")
N_SCORES = 9  # the model's label list: angry, disgusted, fearful, happy, neutral, other, sad, surprised, <unk>


class Emotion2Vec:
    SAMPLE_RATE = 16000

    def __init__(self, device: str, model: str = MODEL):
        from funasr import AutoModel

        self.model = AutoModel(model=model, hub="hf", device=device, disable_update=True, disable_log=True)
        probe = self._run(np.zeros(self.SAMPLE_RATE, np.float32))
        names = [label.split("/")[-1] for label in probe["labels"]]
        self.class_index = [names.index(c) for c in CLASSES]
        self.dim = N_SCORES + int(np.asarray(probe["feats"]).size)

    def _run(self, wav: np.ndarray) -> dict[str, Any]:
        return self.model.generate(wav, granularity="utterance", extract_embedding=True, disable_pbar=True)[0]

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        """[9 class scores | utterance embedding]; zeros for outputs too short to score."""
        if len(wav) < MIN_SECONDS * self.SAMPLE_RATE:
            return np.zeros(self.dim, np.float32)
        r = self._run(wav)
        return np.concatenate([np.asarray(r["scores"], np.float32), np.asarray(r["feats"], np.float32).reshape(-1)])

    def predict(self, vec: np.ndarray) -> str | None:
        s = vec[:N_SCORES]
        if not s.any():
            return None
        return CLASSES[int(np.argmax(s[self.class_index]))]


def uar(gold: list[str], pred: list[str | None]) -> float:
    g, p = np.asarray(gold), np.asarray(pred, dtype=object)
    return float(np.mean([np.mean(p[g == c] == c) for c in CLASSES if (g == c).any()]))


def score(ctx: Context) -> dict[str, dict[str, Any]]:
    items = [it for it in ctx.items() if it.get("emotion") in CLASSES]
    if not items:
        return {}
    model = Emotion2Vec(ctx.device)
    sr = model.SAMPLE_RATE
    gold = [it["emotion"] for it in items]
    src = ctx.cached_arrays(None, "emotion2vec_plus_large", items, sr, model)
    out: dict[str, dict[str, Any]] = {}
    for row, owner in ctx.owners():
        vec = src if owner is None else ctx.cached_arrays(owner, "emotion2vec_plus_large", items, sr, model)
        pred = [model.predict(vec[it["id"]]) for it in items]
        r: dict[str, Any] = {"UAR": uar(gold, pred)}
        if owner is not None:
            dist = [float(np.linalg.norm(vec[it["id"]][N_SCORES:] - src[it["id"]][N_SCORES:])) for it in items]
            r["MED"] = float(np.mean(dist))
            for it, d in zip(items, dist):
                ctx.record(row, it["id"], emo_dist=d)
        for it, p in zip(items, pred):
            ctx.record(row, it["id"], emotion=it["emotion"], emo_pred=p)
        out[row] = r
        print(f"[emo] {row}: " + ", ".join(f"{k} {v:.4f}" for k, v in r.items()), flush=True)
    del model
    free_gpu()
    return out
