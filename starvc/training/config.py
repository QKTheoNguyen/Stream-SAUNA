"""Training config: one YAML per stage, CLI overrides via ``--set a.b=value``."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from starvc.config import ModelConfig


@dataclass
class StageConfig:
    # Groups from starvc.model.TRAINABLE_GROUPS.
    trainable: list[str] = field(default_factory=lambda: ["semantic_adapter", "speaker_adapter", "lm"])
    asr_prob: float = 0.0  # share of samples given the ASR task
    asr_weight: float | None = None  # w'; None = plain sum (single-task stages)


@dataclass
class DataConfig:
    train_packs: list[str] = field(default_factory=list)
    val_packs: list[str] = field(default_factory=list)
    max_batch_seconds: float = 160.0  # padded audio per GPU per step
    bucket_size: int = 2000
    num_workers: int = 4


@dataclass
class OptimConfig:
    lr: float = 1e-4
    weight_decay: float = 0.01
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    warmup_steps: int = 1000
    max_steps: int = 20000
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0


@dataclass
class TrainerConfig:
    precision: str = "bf16-mixed"  # use "16-mixed" on V100
    devices: int | str = "auto"
    # Stage 1 (ASR only) leaves the audio heads without gradients, so DDP must
    # tolerate unused parameters. Only matters with more than one GPU.
    strategy: str = "ddp_find_unused_parameters_true"
    num_nodes: int = 1
    accumulate_grad_batches: int = 1
    log_every_n_steps: int = 50
    val_check_interval: int = 2000
    limit_val_batches: int = 50
    ckpt_every_n_steps: int = 2000
    keep_last: int = 2


@dataclass
class TrainConfig:
    name: str
    model: str | dict[str, Any]  # path to a model YAML, or the model dict inline
    output_dir: str = "${STARVC_DATA}/runs"
    init_from: str | None = None  # export dir of a previous stage
    seed: int = 0
    stage: StageConfig = field(default_factory=StageConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)

    @property
    def run_dir(self) -> Path:
        return Path(expand_env(self.output_dir)) / self.name

    def model_config(self) -> ModelConfig:
        if isinstance(self.model, dict):
            return ModelConfig.from_dict(self.model.get("model", self.model))
        return ModelConfig.from_yaml(self.model)

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: list[str] | None = None) -> "TrainConfig":
        d = yaml.safe_load(Path(path).read_text())
        for o in overrides or []:
            key, _, value = o.partition("=")
            node = d
            *parents, leaf = key.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = yaml.safe_load(value)
        return _build(cls, expand_env(d))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def expand_env(value: Any) -> Any:
    """Expand ``$VAR`` / ``${VAR}`` in every string; fail on unset variables."""
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, str) and "$" in value:
        missing = [m for m in re.findall(r"\$\{?(\w+)\}?", value) if m not in os.environ]
        if missing:
            raise KeyError(f"Unset environment variable(s) {missing} in {value!r}; source local.env")
        return os.path.expandvars(value)
    return value


def _build(cls, d: dict[str, Any]):
    known = {f.name: f for f in fields(cls)}
    unknown = set(d) - set(known)
    if unknown:
        raise KeyError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for k, v in d.items():
        sub = {"stage": StageConfig, "data": DataConfig, "optim": OptimConfig, "trainer": TrainerConfig}.get(k)
        kwargs[k] = _build(sub, v) if sub is not None and cls is TrainConfig and not is_dataclass(v) else v
    return cls(**kwargs)
