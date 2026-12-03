"""StarVC losses (paper Sec. 2.2).

L_ASR = CE(text)
L_VC  = w * CE(text) + (1 - w) * sum_i lambda_i * CE(audio_i)
L     = w' * L_ASR + (1 - w') * L_VC      (or a plain sum when w' is None)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from starvc.config import LossConfig

if TYPE_CHECKING:
    from starvc.model import StarVCModel


def starvc_loss(
    model: "StarVCModel",
    hidden: torch.Tensor,
    grid: torch.Tensor,
    mask: torch.Tensor,
    tasks: list[str],
    cfg: LossConfig,
) -> dict[str, torch.Tensor]:
    """hidden (B, S, dim) predicts grid (B, 1+K, S) where mask (B, 1+K, S) is True."""
    is_vc = torch.tensor([t == "vc" for t in tasks], device=hidden.device)
    out: dict[str, torch.Tensor] = {}

    def ce(row: int, samples: torch.Tensor, head) -> torch.Tensor | None:
        m = mask[:, row] & samples[:, None]
        if not m.any():
            return None
        # Only project the positions that count: the text vocab is ~150k.
        return F.cross_entropy(head(hidden[m]).float(), grid[:, row][m])

    loss_asr = ce(0, ~is_vc, model.backbone.text_logits)
    loss_vc = None
    if is_vc.any():
        text_vc = ce(0, is_vc, model.backbone.text_logits)
        audio = hidden.new_zeros(())
        for k, (head, lam) in enumerate(zip(model.audio_heads, cfg.codebook_weights)):
            a = ce(1 + k, is_vc, head)
            out[f"audio_loss_{k}"] = a.detach()
            audio = audio + lam * a
        loss_vc = cfg.text_weight * text_vc + (1 - cfg.text_weight) * audio
        out["vc_text_loss"] = text_vc.detach()
        out["vc_audio_loss"] = audio.detach()
        out["vc_loss"] = loss_vc.detach()
    if loss_asr is not None:
        out["asr_loss"] = loss_asr.detach()

    wa = 1.0 if cfg.asr_weight is None else cfg.asr_weight
    wv = 1.0 if cfg.asr_weight is None else 1.0 - cfg.asr_weight
    total = hidden.new_zeros(())
    if loss_asr is not None:
        total = total + wa * loss_asr
    if loss_vc is not None:
        total = total + wv * loss_vc
    out["loss"] = total
    return out
