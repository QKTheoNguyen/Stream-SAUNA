"""Inference checkpoints: safetensors of the trainable weights + the model config.

An export directory holds ``model.safetensors`` and ``config.yaml``. Frozen
pretrained modules are not stored; they are rebuilt from their hub names.
"""

from __future__ import annotations

from pathlib import Path

import torch

from starvc.config import ModelConfig
from starvc.model import FROZEN, StarVCModel


def _dedupe(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    # Tied weights (e.g. Qwen embed_tokens / lm_head) share storage, which
    # safetensors rejects; keep the first name, the tie restores the other.
    seen: set[tuple[int, int, tuple]] = set()
    out = {}
    for k, v in state.items():
        key = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape))
        if key in seen:
            continue
        seen.add(key)
        out[k] = v.detach().contiguous().cpu()
    return out


def save_export(model: StarVCModel, out_dir: str | Path) -> Path:
    import yaml
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(_dedupe(model.trainable_state_dict()), out / "model.safetensors")
    (out / "config.yaml").write_text(yaml.safe_dump({"model": model.cfg.to_dict()}, sort_keys=False))
    return out


def load_trainable(model: StarVCModel, path: str | Path, skip: list[str] | tuple[str, ...] = ()) -> None:
    """Load trainable weights; only frozen modules and tied duplicates may be missing.

    Top-level modules in ``skip`` are not loaded and keep their fresh init.
    """
    from safetensors.torch import load_file

    state = {k: v for k, v in load_file(str(path)).items() if k.split(".")[0] not in skip}
    missing, unexpected = model.load_state_dict(state, strict=False)
    tied = set(model.trainable_state_dict()) - set(_dedupe(model.trainable_state_dict()))
    missing = [k for k in missing if k.split(".")[0] not in (*FROZEN, *skip) and k not in tied]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch. missing={missing[:5]} unexpected={unexpected[:5]}")


def load_export(export_dir: str | Path, device: str | torch.device = "cpu") -> StarVCModel:
    d = Path(export_dir)
    model = StarVCModel(ModelConfig.from_yaml(d / "config.yaml"))
    load_trainable(model, d / "model.safetensors")
    return model.to(device).eval()
