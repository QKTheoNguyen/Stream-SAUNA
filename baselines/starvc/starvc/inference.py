"""Inference API (no training dependencies).

    vc = StarVC.from_pretrained("/path/to/export")      # or a Hugging Face repo id
    vc.set_target(target_wav)                           # or vc.set_target_from_pool("random")
    out = vc.convert(source_wav)                        # (time,) at StarVC.SAMPLE_RATE
    print(vc.last_text)
"""

from __future__ import annotations

import dataclasses
import json
import random
from pathlib import Path

import torch

from starvc.checkpoint import load_export
from starvc.model import StarVCModel

POOL_FILE = "speaker_pool.safetensors"


class StarVC:
    SAMPLE_RATE = 24000
    # Inputs longer than this are split at low-energy points (Whisper sees <= 30 s).
    MAX_SECONDS = 20.0

    def __init__(self, model: StarVCModel, pool: dict[str, torch.Tensor] | None = None):
        assert model.cfg.sample_rate == self.SAMPLE_RATE
        self.model = model.eval()
        self.pool = pool or {}
        self.target: torch.Tensor | None = None  # raw speaker-encoder output, (E,) or (Ns, E)
        self.last_text: str = ""

    @classmethod
    def from_pretrained(cls, name_or_path: str | Path, device: str | torch.device | None = None) -> "StarVC":
        path = Path(name_or_path)
        if not path.is_dir():
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(str(name_or_path)))
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(load_export(path, device), load_pool(path / POOL_FILE) if (path / POOL_FILE).exists() else None)

    @property
    def device(self) -> torch.device:
        return self.model.device

    # ---------------------------------------------------------------- target

    @torch.no_grad()
    def speaker_embedding(self, wav: torch.Tensor) -> torch.Tensor:
        wav = _mono(wav).to(self.device)
        return self.model.speaker_embedding(wav[None], torch.tensor([wav.numel()], device=self.device))[0]

    def set_target(self, wav: torch.Tensor) -> None:
        """Target speaker from a mono waveform at SAMPLE_RATE."""
        self.target = self.speaker_embedding(wav)

    def set_target_from_pool(self, speaker: str = "random", seed: int | None = None) -> str:
        """Target speaker from the bundled pool; returns the chosen speaker id."""
        if not self.pool:
            raise RuntimeError(f"No {POOL_FILE} in this export")
        if speaker == "random":
            speaker = random.Random(seed).choice(sorted(self.pool))
        self.target = self.pool[speaker].to(self.device)
        return speaker

    # ------------------------------------------------------------- inference

    def convert(self, wav: torch.Tensor) -> torch.Tensor:
        """Mono (time,) or (1, time) at SAMPLE_RATE -> converted (time,)."""
        if self.target is None:
            raise RuntimeError("Call set_target() or set_target_from_pool() first")
        chunks = split_on_silence(_mono(wav), int(self.MAX_SECONDS * self.SAMPLE_RATE))
        outs = self.convert_batch(chunks, [self.target] * len(chunks))
        self.last_text = " ".join(t for _, t in outs if t)
        return torch.cat([w for w, _ in outs])

    def resynthesize(self, wav: torch.Tensor) -> torch.Tensor:
        """Reconstruct speech with the source's own voice (no anonymization)."""
        previous = self.target
        try:
            self.target = self.speaker_embedding(wav)
            return self.convert(wav)
        finally:
            self.target = previous

    @torch.no_grad()
    def convert_batch(
        self, sources: list[torch.Tensor], targets: list[torch.Tensor], seed: int | None = 0
    ) -> list[tuple[torch.Tensor, str]]:
        """Convert several (<= MAX_SECONDS) utterances at once.

        ``targets`` are raw speaker embeddings (from ``speaker_embedding``).
        Returns (waveform (time,), text) per source.
        """
        m, dev = self.model, self.device
        if seed is not None:
            torch.manual_seed(seed)
        lens = torch.tensor([s.numel() for s in sources], device=dev)
        wav = torch.nn.utils.rnn.pad_sequence([_mono(s) for s in sources], batch_first=True).to(dev)
        feats, feat_lens = m.semantic_features(wav, lens)
        prefixes = m.build_prefixes(["vc"] * len(sources), feats, feat_lens, torch.stack([t.to(dev) for t in targets]))
        # Output frames should track source duration; cap generously above it.
        max_frames = int(lens.max().item() / self.SAMPLE_RATE * m.codec.frame_rate * 1.5) + 25
        sampling = dataclasses.replace(m.cfg.sampling, max_steps=max_frames + m.spec.max_delay + 1)
        results = m.generate(prefixes, ["vc"] * len(sources), sampling)

        n = [r["codes"].shape[1] for r in results]
        codes = torch.zeros(len(results), m.spec.num_codebooks, max(max(n), 1), dtype=torch.long, device=dev)
        for i, r in enumerate(results):
            codes[i, :, : n[i]] = r["codes"]
        audio = m.codec.decode(codes).float().cpu()
        hop = m.codec.hop_length
        out = []
        for i, r in enumerate(results):
            text = m.tokenizer.decode(r["text_ids"].tolist()).strip()
            out.append((audio[i, : n[i] * hop].clone(), text))
        return out


def _mono(wav: torch.Tensor) -> torch.Tensor:
    if wav.dim() == 2 and wav.shape[0] == 1:
        wav = wav[0]
    if wav.dim() != 1:
        raise ValueError(f"Expected mono (time,) or (1, time), got {tuple(wav.shape)}")
    return wav.float()  # new tensor or same values; never modified in place


def split_on_silence(wav: torch.Tensor, max_len: int, search: int | None = None, frame: int = 480) -> list[torch.Tensor]:
    """Split into chunks <= max_len, cutting at the quietest frame near each limit."""
    search = search or max_len // 4
    chunks, start = [], 0
    while wav.numel() - start > max_len:
        lo = start + max_len - search
        window = wav[lo : start + max_len]
        energy = window[: window.numel() // frame * frame].reshape(-1, frame).pow(2).mean(1)
        cut = lo + int(energy.argmin()) * frame + frame // 2
        chunks.append(wav[start:cut])
        start = cut
    chunks.append(wav[start:])
    return chunks


def save_pool(path: str | Path, pool: dict[str, torch.Tensor]) -> None:
    from safetensors.torch import save_file

    names = sorted(pool)
    save_file(
        {"embeddings": torch.stack([pool[n].float() for n in names]).contiguous()},
        str(path),
        metadata={"speakers": json.dumps(names)},
    )


def load_pool(path: str | Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        names = json.loads(f.metadata()["speakers"])
        emb = f.get_tensor("embeddings")
    return dict(zip(names, emb))
