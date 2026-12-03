"""Cache frozen-module outputs (codec codes, speaker embeddings) for packs.

    python -m starvc.data.extract --config baselines/starvc/configs/starvc.yaml --packs packs/train_clean_100 \
        --roles codec speaker_encoder

Each output goes to ``<pack>/features/<cache_name(role, spec)>``, so switching a
module in the config gives it its own cache instead of reusing a stale one.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from starvc import registry
from starvc.config import ModelConfig
from anonbench.data.packed import PackedCorpus, cache_name, write_features


def _batches(corpus: PackedCorpus, max_samples: int):
    """Length-sorted batches of indices with at most ``max_samples`` padded samples."""
    order = sorted(range(len(corpus)), key=lambda i: corpus.rows[i]["num_samples"])
    batch: list[int] = []
    for i in order:
        n = corpus.rows[i]["num_samples"]
        if batch and n * (len(batch) + 1) > max_samples:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


@torch.no_grad()
def extract(corpus: PackedCorpus, role: str, spec: dict, device: str, batch_seconds: float = 300.0) -> Path:
    from torchaudio.functional import resample

    module = registry.build(role, spec).to(device).eval()
    sr_in, sr_out = corpus.sample_rate, module.sample_rate
    outputs: list[np.ndarray | None] = [None] * len(corpus)
    t0, done = time.time(), 0
    for batch in _batches(corpus, int(batch_seconds * sr_in)):
        wavs = [torch.from_numpy(corpus.audio(i)) for i in batch]
        lens = torch.tensor([w.numel() for w in wavs], device=device)
        wav = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True).to(device)
        if sr_in != sr_out:
            wav = resample(wav, sr_in, sr_out)
            lens = torch.div(lens * sr_out + sr_in - 1, sr_in, rounding_mode="floor")
        if role == "codec":
            codes, n = module.encode(wav, lens)
            for j, i in enumerate(batch):
                outputs[i] = codes[j, :, : n[j]].T.cpu().numpy()  # (T, K)
        elif role == "speaker_encoder":
            emb = module(wav, lens).float().cpu().numpy()
            for j, i in enumerate(batch):
                outputs[i] = emb[j].reshape(-1, emb.shape[-1])  # (1 or Ns, E)
        else:
            raise ValueError(f"Caching not supported for role {role!r}")
        done += len(batch)
        if done % 5000 < len(batch):
            print(f"[{role}] {done}/{len(corpus)} in {time.time() - t0:.0f}s", flush=True)

    dtype = "int16" if role == "codec" else "float16"
    root = corpus.root / "features" / cache_name(role, spec)
    write_features(root, outputs, dtype, spec)  # type: ignore[arg-type]
    return root


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--packs", nargs="+", required=True)
    p.add_argument("--roles", nargs="+", default=["codec", "speaker_encoder"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-seconds", type=float, default=300.0)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    cfg = ModelConfig.from_yaml(a.config)
    for pack in a.packs:
        corpus = PackedCorpus(pack)
        for role in a.roles:
            spec = getattr(cfg, role)
            name = cache_name(role, spec)
            if corpus.has_features(name) and not a.overwrite:
                print(f"skip {pack}: {name} exists")
                continue
            print(f"{pack}: {role} -> {name}", flush=True)
            extract(corpus, role, spec, a.device, a.batch_seconds)


if __name__ == "__main__":
    main()
