"""Plain dataclass configs, loadable from YAML (no Hydra in the core)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class LossConfig:
    # w: text vs. audio balance inside the VC loss.
    text_weight: float = 0.5
    # lambda_i per codebook; length must equal the codec's num_codebooks.
    codebook_weights: list[float] = field(
        default_factory=lambda: [1.0, 1.0, 0.9, 0.9, 0.8, 0.8, 0.7, 0.7]
    )
    # w': ASR vs. VC balance. None = plain sum of the tasks present (single-task stages).
    asr_weight: float | None = None


@dataclass
class SamplingConfig:
    text_temperature: float = 0.0  # 0 = greedy
    audio_temperature: float = 0.8
    audio_top_k: int = 50
    max_steps: int = 500  # 40 s at 12.5 Hz


@dataclass
class ModelConfig:
    semantic_encoder: dict[str, Any]
    speaker_encoder: dict[str, Any]
    codec: dict[str, Any]
    backbone: dict[str, Any]
    tokenizer: dict[str, Any]
    semantic_adapter: dict[str, Any] = field(default_factory=dict)
    speaker_adapter: dict[str, Any] = field(default_factory=dict)
    # Per-codebook delay; None = MusicGen default (k + 1).
    delays: list[int] | None = None
    # Public I/O rate of the model.
    sample_rate: int = 24000
    loss: LossConfig = field(default_factory=LossConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        d = dict(d)
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise KeyError(f"Unknown ModelConfig keys: {sorted(unknown)}")
        if "loss" in d:
            d["loss"] = LossConfig(**d["loss"])
        if "sampling" in d:
            d["sampling"] = SamplingConfig(**d["sampling"])
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        import yaml

        with open(path) as f:
            d = yaml.safe_load(f)
        return cls.from_dict(d.get("model", d))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
