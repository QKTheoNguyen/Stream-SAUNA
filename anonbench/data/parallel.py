"""Synthetic parallel data (paper 2.3): every utterance re-voiced as another speaker.

    python -m anonbench.data.parallel --pack packs/train_clean_100 \
        --out packs/parallel/train_clean_100 --shard 0 --num-shards 4

Each shard is a PackedCorpus (``<out>/shard-SS-of-NN``) with one row per
utterance of the source pack: same ``id`` and ``text``, the original
``speaker``, and ``voice`` = the speaker whose timbre it now has. Training
(``StarVCDataset(parallel_packs=...)``) feeds this audio to the semantic
encoder and keeps the real utterance as the target, so the voice must come
from the speaker reference.

The converter is OpenVoice V2's tone color converter. Its package pins old
dependencies, so it is installed without them (see README); only the model
code is used, without the watermark.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import torch

from anonbench.data.pack import _encode_flac
from anonbench.data.packed import PackedCorpus


class VoiceConverter(Protocol):
    sample_rate: int

    def embed(self, wavs: list[torch.Tensor]) -> torch.Tensor: ...
    def convert(self, wav: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor: ...


class OpenVoiceConverter:
    """OpenVoice V2 tone color converter on tensors (mirrors ``openvoice.api``)."""

    def __init__(self, device: str = "cuda", repo: str = "myshell-ai/OpenVoiceV2", tau: float = 0.3):
        from huggingface_hub import hf_hub_download
        from openvoice import utils
        from openvoice.models import SynthesizerTrn

        config = hf_hub_download(repo, "converter/config.json")
        ckpt = hf_hub_download(repo, "converter/checkpoint.pth")
        self.hps = utils.get_hparams_from_file(config)
        self.model = SynthesizerTrn(
            len(getattr(self.hps, "symbols", [])),
            self.hps.data.filter_length // 2 + 1,
            n_speakers=self.hps.data.n_speakers,
            **self.hps.model,
        ).to(device).eval()
        state = torch.load(ckpt, map_location=device, weights_only=True)
        missing, _ = self.model.load_state_dict(state["model"], strict=False)
        if missing:
            raise RuntimeError(f"OpenVoice checkpoint misses {missing[:5]}")
        self.device, self.tau = device, tau
        self.sample_rate: int = self.hps.data.sampling_rate

    def _spec(self, wav: torch.Tensor) -> torch.Tensor:
        from openvoice.mel_processing import spectrogram_torch

        h = self.hps.data
        return spectrogram_torch(wav[None].to(self.device), h.filter_length, h.sampling_rate, h.hop_length, h.win_length, center=False)

    @torch.no_grad()
    def embed(self, wavs: list[torch.Tensor]) -> torch.Tensor:
        """Mean tone color embedding of several clips of one speaker."""
        return torch.stack([self.model.ref_enc(self._spec(w).transpose(1, 2)).unsqueeze(-1) for w in wavs]).mean(0)

    @torch.no_grad()
    def convert(self, wav: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        spec = self._spec(wav)
        lens = torch.tensor([spec.shape[-1]], device=self.device)
        out = self.model.voice_conversion(spec, lens, sid_src=src, sid_tgt=tgt, tau=self.tau)[0]
        return out[0, 0].float().cpu()


def pick_voice(uid: str, speaker: str, speakers: list[str], seed: int) -> str:
    """Target voice for one utterance: deterministic, never its own speaker."""
    others = [s for s in speakers if s != speaker]
    return random.Random(f"{seed}:{uid}").choice(others)


def build_parallel_shard(
    corpus: PackedCorpus,
    converter: VoiceConverter,
    out: str | Path,
    shard: int = 0,
    num_shards: int = 1,
    refs_per_speaker: int = 8,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> dict:
    """Convert rows ``shard::num_shards`` of ``corpus`` into a PackedCorpus at ``out``."""
    import torchaudio.functional as AF

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sr, csr = corpus.sample_rate, converter.sample_rate

    def load(i: int) -> torch.Tensor:
        return AF.resample(torch.from_numpy(corpus.audio(i)), sr, csr) if sr != csr else torch.from_numpy(corpus.audio(i))

    by_speaker: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(corpus.rows):
        by_speaker[row["speaker"]].append(i)
    speakers = sorted(by_speaker)
    if len(speakers) < 2:
        raise ValueError(f"{corpus.root}: need at least two speakers")

    # Every speaker can be a target voice, so all embeddings are needed in every shard.
    t0 = time.time()
    rng = random.Random(seed)
    embs = {}
    for spk in speakers:
        idx = by_speaker[spk]
        refs = rng.sample(idx, min(refs_per_speaker, len(idx)))
        embs[spk] = converter.embed([load(i) for i in refs])
    log(f"{len(speakers)} speaker embeddings in {time.time() - t0:.0f}s")

    rows = list(range(shard, len(corpus), num_shards))
    stats = {"utterances": 0, "seconds": 0.0, "clipped": 0}
    offset, t0 = 0, time.time()
    with open(out / "audio.bin.tmp", "wb") as blob, open(out / "index.jsonl.tmp", "w") as index:
        for n, i in enumerate(rows):
            row = corpus.rows[i]
            voice = pick_voice(row["id"], row["speaker"], speakers, seed)
            wav = converter.convert(load(i), embs[row["speaker"]], embs[voice])
            if csr != sr:
                wav = AF.resample(wav, csr, sr)
            wav = wav.numpy()
            peak = float(np.abs(wav).max(initial=0.0))
            if peak > 1.0:
                wav = wav / peak
                stats["clipped"] += 1
            data = _encode_flac(wav, sr)
            blob.write(data)
            index.write(json.dumps({
                "id": row["id"], "speaker": row["speaker"], "voice": voice, "text": row["text"],
                "num_samples": len(wav), "offset": offset, "nbytes": len(data),
            }) + "\n")
            offset += len(data)
            stats["utterances"] += 1
            stats["seconds"] += len(wav) / sr
            if (n + 1) % 1000 == 0:
                el = time.time() - t0
                log(f"{n + 1}/{len(rows)} in {el:.0f}s ({el / stats['seconds']:.3f} s per audio s)")
    (out / "audio.bin.tmp").rename(out / "audio.bin")
    (out / "index.jsonl.tmp").rename(out / "index.jsonl")
    meta = {
        "sample_rate": sr, "num_utterances": stats["utterances"], "source": str(corpus.root),
        "parallel": {"converter": type(converter).__name__, "shard": shard, "num_shards": num_shards, "seed": seed},
        "stats": stats,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))  # written last: marks the shard complete
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", required=True)
    p.add_argument("--out", required=True, help="directory holding the shard-SS-of-NN packs")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tau", type=float, default=0.3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    out = Path(a.out) / f"shard-{a.shard:02d}-of-{a.num_shards:02d}"
    if (out / "meta.json").exists():
        print(f"skip: {out} is complete")
        return
    converter = OpenVoiceConverter(a.device, tau=a.tau)
    stats = build_parallel_shard(PackedCorpus(a.pack), converter, out, a.shard, a.num_shards, seed=a.seed)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
