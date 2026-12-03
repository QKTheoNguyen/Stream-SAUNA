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
    # Share of VC samples that use the synthetic re-voiced copy from
    # data.parallel_packs (paper: 0.5 in stage 2, 0.2 in stage 3).
    parallel_prob: float = 0.0
    # Where the copy goes. "target" (paper): real source, copy as target audio,
    # so real sources are seen with another voice. "source" (exp002-exp003):
    # copy as source, real target; the model learns to convert only
    # synthetic-sounding input. "target" needs codec + speaker features on the
    # parallel packs.
    parallel_side: str = "source"
    # VC speaker reference from the target clip itself instead of another
    # utterance of the same speaker (for a parallel target: the copy itself).
    same_utterance_ref: bool = False
    # Share of VC samples whose source gets a random pitch + formant shift
    # (starvc.data.perturb) before the semantic encoder.
    perturb_prob: float = 0.0

    def __post_init__(self):
        if self.parallel_side not in ("source", "target"):
            raise ValueError(f"stage.parallel_side must be 'source' or 'target', got {self.parallel_side!r}")


@dataclass
class DataConfig:
    train_packs: list[str] = field(default_factory=list)
    val_packs: list[str] = field(default_factory=list)
    # Synthetic parallel packs (anonbench.data.parallel), matched to train and val
    # utterances by id; glob patterns allowed.
    parallel_packs: list[str] = field(default_factory=list)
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
    min_lr_ratio: float = 0.1  # floor of both schedules, as a fraction of lr
    grad_clip: float = 1.0
    # After warmup: "cosine" decays to min_lr_ratio at max_steps; "plateau" keeps
    # lr flat and multiplies it by plateau_factor when trainer.monitor has not
    # improved for plateau_patience validation rounds.
    schedule: str = "cosine"
    plateau_factor: float = 0.5
    plateau_patience: int = 2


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
    # Validation metric for the best checkpoint, early stopping and the plateau
    # schedule. The export is taken from the best checkpoint (export_last/ holds
    # the final weights).
    monitor: str = "val/loss"
    min_delta: float = 0.0  # smaller improvements count as no improvement
    early_stop_patience: int | None = None  # validation rounds; None = off
    # Checkpoints are only needed to resume; a finished run keeps its exports.
    keep_checkpoints: bool = False


@dataclass
class TrainConfig:
    name: str
    model: str | dict[str, Any]  # path to a model YAML, or the model dict inline
    output_dir: str = "${STARVC_DATA}/runs"
    init_from: str | None = None  # export dir of a previous stage
    # Top-level modules left at fresh init when loading init_from, e.g.
    # [speaker_adapter] after switching to a speaker encoder of another size.
    init_skip: list[str] = field(default_factory=list)
    seed: int = 0
    stage: StageConfig = field(default_factory=StageConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    experiment: str | None = None  # set by starvc.experiments
    description: str = ""

    @property
    def run_dir(self) -> Path:
        return Path(expand_env(self.output_dir)) / self.name

    def model_config(self) -> ModelConfig:
        if isinstance(self.model, dict):
            return ModelConfig.from_dict(self.model.get("model", self.model))
        return ModelConfig.from_yaml(self.model)

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: list[str] | dict[str, Any] | None = None) -> "TrainConfig":
        """``overrides``: ``["a.b=value", ...]`` (values parsed as YAML) or ``{"a.b": value}``.

        ``model.*`` keys edit the model config, loading it inline from its YAML if needed.
        """
        d = yaml.safe_load(Path(path).read_text())
        if isinstance(overrides, list):
            overrides = {k: yaml.safe_load(v) for k, _, v in (o.partition("=") for o in overrides)}
        for key, value in (overrides or {}).items():
            *parents, leaf = key.split(".")
            if parents and parents[0] == "model" and isinstance(d.get("model"), str):
                d["model"] = ModelConfig.from_yaml(d["model"]).to_dict()
            node = d
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = value
        return _build(cls, expand_env(d))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def resolved_dict(self) -> dict[str, Any]:
        """Like to_dict, with the model config inlined; loads back with from_yaml."""
        d = self.to_dict()
        d["model"] = self.model_config().to_dict()
        return d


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
