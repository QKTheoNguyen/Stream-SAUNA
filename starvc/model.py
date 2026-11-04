"""StarVC: [speaker] + [semantic frames] + [task SEP] -> text + delayed audio grid."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from starvc import registry
from starvc.config import ModelConfig, SamplingConfig
from starvc.losses import starvc_loss
from starvc.modules.adapters import SemanticAdapter, SpeakerAdapter
from starvc.sequence import StreamSpec, build_grid, undelay

TASKS = ("asr", "vc")
FROZEN = ("semantic_encoder", "speaker_encoder", "codec")
TRAINABLE_GROUPS = {
    "semantic_adapter": ("semantic_adapter",),
    "speaker_adapter": ("speaker_adapter",),
    "lm": ("backbone", "audio_embeddings", "audio_heads", "task_embeddings"),
}


def resample(wav: torch.Tensor, lengths: torch.Tensor, sr_in: int, sr_out: int):
    if sr_in == sr_out:
        return wav, lengths
    import torchaudio.functional as AF

    wav = AF.resample(wav, sr_in, sr_out)
    lengths = torch.div(lengths * sr_out + sr_in - 1, sr_in, rounding_mode="floor")
    return wav, lengths


def _sample(logits: torch.Tensor, temperature: float, top_k: int = 0) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k > 0:
        kth = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(logits.softmax(-1), 1).squeeze(-1)


class StarVCModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.semantic_encoder = registry.build("semantic_encoder", cfg.semantic_encoder)
        self.speaker_encoder = registry.build("speaker_encoder", cfg.speaker_encoder)
        self.codec = registry.build("codec", cfg.codec)
        self.backbone = registry.build("backbone", cfg.backbone)
        self.tokenizer = registry.build("tokenizer", cfg.tokenizer)

        dim = self.backbone.dim
        self.semantic_adapter = SemanticAdapter(self.semantic_encoder.output_dim, dim, **cfg.semantic_adapter)
        self.speaker_adapter = SpeakerAdapter(self.speaker_encoder.output_dim, dim, **cfg.speaker_adapter)

        K = self.codec.num_codebooks
        delays = tuple(cfg.delays) if cfg.delays is not None else tuple(range(1, K + 1))
        if len(delays) != K:
            raise ValueError(f"{len(delays)} delays for {K} codebooks")
        if len(cfg.loss.codebook_weights) != K:
            raise ValueError(f"{len(cfg.loss.codebook_weights)} codebook_weights for {K} codebooks")
        tok = self.tokenizer
        if max(tok.eos_id, tok.pad_id) >= self.backbone.text_vocab_size:
            raise ValueError("Tokenizer EOS/PAD ids fall outside the backbone text vocab")
        self.spec = StreamSpec(self.codec.codebook_size, delays, tok.eos_id, tok.pad_id)

        V = self.spec.audio_vocab_size
        self.audio_embeddings = nn.ModuleList(nn.Embedding(V, dim) for _ in range(K))
        self.audio_heads = nn.ModuleList(nn.Linear(dim, V, bias=False) for _ in range(K))
        # Learned separator per task, placed between prefix and output grid.
        self.task_embeddings = nn.Embedding(len(TASKS), dim)
        # Match the LM's init scale (Qwen: 0.02); PyTorch's default std=1
        # embeddings would swamp the pretrained text embeddings they are summed with.
        for m in (*self.audio_embeddings, *self.audio_heads, self.task_embeddings):
            nn.init.normal_(m.weight, std=0.02)

        for name in FROZEN:
            getattr(self, name).requires_grad_(False)
        self.train()

    # ------------------------------------------------------------------ setup

    def train(self, mode: bool = True):
        super().train(mode)
        for name in FROZEN:
            getattr(self, name).eval()
        return self

    def set_trainable(self, groups: list[str] | tuple[str, ...]) -> None:
        """Freeze everything except the named groups (see TRAINABLE_GROUPS)."""
        self.requires_grad_(False)
        for g in groups:
            for name in TRAINABLE_GROUPS[g]:
                getattr(self, name).requires_grad_(True)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Weights of the non-frozen parts only (what a checkpoint needs)."""
        return {k: v for k, v in self.state_dict().items() if k.split(".")[0] not in FROZEN}

    # ------------------------------------------------------------ conditions

    @property
    def device(self) -> torch.device:
        return self.task_embeddings.weight.device

    def semantic_features(self, wav, lengths, sample_rate: int | None = None):
        """Raw frozen-encoder features (cacheable)."""
        enc = self.semantic_encoder
        wav, lengths = resample(wav, lengths, sample_rate or self.cfg.sample_rate, enc.sample_rate)
        with torch.no_grad():
            return enc(wav, lengths)

    def speaker_embedding(self, wav, lengths, sample_rate: int | None = None):
        """Raw frozen-encoder speaker embedding (cacheable)."""
        enc = self.speaker_encoder
        wav, lengths = resample(wav, lengths, sample_rate or self.cfg.sample_rate, enc.sample_rate)
        with torch.no_grad():
            return enc(wav, lengths)

    def build_prefixes(
        self,
        tasks: list[str],
        semantic_feats: torch.Tensor,
        semantic_lens: torch.Tensor,
        speaker_emb: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        sem, sem_lens = self.semantic_adapter(semantic_feats, semantic_lens)
        spk = self.speaker_adapter(speaker_emb) if speaker_emb is not None else None
        prefixes = []
        for i, task in enumerate(tasks):
            parts = []
            if task == "vc":
                if spk is None:
                    raise ValueError("VC sample without speaker embedding")
                parts.append(spk[i])
            parts.append(sem[i, : sem_lens[i]])
            parts.append(self.task_embeddings.weight[TASKS.index(task)][None])
            prefixes.append(torch.cat(parts))
        return prefixes

    def _conditions(self, batch: dict[str, Any]) -> list[torch.Tensor]:
        if "semantic_feats" in batch:
            feats, lens = batch["semantic_feats"], batch["semantic_lens"]
        else:
            feats, lens = self.semantic_features(batch["source_wav"], batch["source_lens"], batch.get("sample_rate"))
        spk = batch.get("speaker_emb")
        if spk is None and "target_wav" in batch:
            spk = self.speaker_embedding(batch["target_wav"], batch["target_lens"], batch.get("sample_rate"))
        return self.build_prefixes(batch["tasks"], feats, lens, spk)

    def embed_grid(self, grid: torch.Tensor) -> torch.Tensor:
        """grid (..., 1+K, S) -> (..., S, dim): sum of per-stream embeddings."""
        x = self.backbone.embed_text(grid[..., 0, :])
        for k, emb in enumerate(self.audio_embeddings):
            x = x + emb(grid[..., 1 + k, :])
        return x

    # ---------------------------------------------------------------- train

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Teacher-forced loss.

        batch keys: ``tasks`` (list of "asr"/"vc"), ``text_ids`` (list of (L,)),
        ``codes`` (list of (K, T) or None for ASR), and either ``source_wav`` +
        ``source_lens`` or cached ``semantic_feats`` + ``semantic_lens``; VC
        samples also need ``speaker_emb`` or ``target_wav`` + ``target_lens``.
        """
        prefixes = self._conditions(batch)
        grids, masks = zip(*(build_grid(t, c, self.spec) for t, c in zip(batch["text_ids"], batch["codes"])))
        S = [g.shape[1] for g in grids]
        grid = self._pad_grids(grids).to(self.device)
        mask = pad_sequence([m.T for m in masks], batch_first=True).transpose(1, 2).to(self.device)

        grid_emb = self.embed_grid(grid)  # (B, Smax, dim)
        # Input at step s is the grid column s-1; the SEP position predicts column 0.
        seqs = [torch.cat([p, grid_emb[i, : S[i] - 1]]) for i, p in enumerate(prefixes)]
        offsets = torch.tensor([p.shape[0] - 1 for p in prefixes], device=self.device)
        embeds = pad_sequence(seqs, batch_first=True)
        lens = torch.tensor([s.shape[0] for s in seqs], device=self.device)
        L = embeds.shape[1]
        attn = torch.arange(L, device=self.device)[None] < lens[:, None]
        pos = torch.arange(L, device=self.device)[None].expand(len(seqs), -1)

        hidden, _ = self.backbone(embeds, attn, pos)
        idx = (offsets[:, None] + torch.arange(grid.shape[2], device=self.device)[None]).clamp(max=L - 1)
        out = hidden.gather(1, idx[..., None].expand(-1, -1, hidden.shape[-1]))
        return starvc_loss(self, out, grid, mask, batch["tasks"], self.cfg.loss)

    def _pad_grids(self, grids) -> torch.Tensor:
        Smax = max(g.shape[1] for g in grids)
        out = []
        for g in grids:
            pad = Smax - g.shape[1]
            if pad:
                fill = torch.full((g.shape[0], pad), self.spec.audio_pad, dtype=g.dtype)
                fill[0] = self.spec.text_pad
                g = torch.cat([g, fill], dim=1)
            out.append(g)
        return torch.stack(out)

    # -------------------------------------------------------------- generate

    @torch.no_grad()
    def generate(
        self, prefixes: list[torch.Tensor], tasks: list[str], sampling: SamplingConfig | None = None
    ) -> list[dict[str, torch.Tensor | None]]:
        """Auto-regressive decoding with KV cache. Prefixes are left-padded.

        Returns per sample ``{"text_ids": (L,), "codes": (K, T) or None}``.
        """
        sc = sampling or self.cfg.sampling
        spec, dev = self.spec, self.device
        B, K = len(prefixes), spec.num_codebooks
        P = max(p.shape[0] for p in prefixes)
        embeds = torch.stack([F.pad(p, (0, 0, P - p.shape[0], 0)) for p in prefixes])
        attn = torch.arange(P, device=dev)[None] >= torch.tensor([P - p.shape[0] for p in prefixes], device=dev)[:, None]
        pos = (attn.long().cumsum(1) - 1).clamp(min=0)

        hidden, past = self.backbone(embeds, attn, pos, None, use_cache=True)
        h, last_pos = hidden[:, -1], pos[:, -1]

        is_vc = torch.tensor([t == "vc" for t in tasks], device=dev)
        text_done = torch.zeros(B, dtype=torch.bool, device=dev)
        frames = torch.full((B,), -1, dtype=torch.long, device=dev)  # set when codebook 0 emits EOS
        cs = spec.codebook_size
        columns = []
        for s in range(sc.max_steps):
            tl = self.backbone.text_logits(h).float()
            tl[:, spec.text_pad] = float("-inf")
            t = _sample(tl, sc.text_temperature)
            t = torch.where(text_done, torch.full_like(t, spec.text_pad), t)
            text_done |= t == spec.text_eos

            col = [t]
            for k, d in enumerate(spec.delays):
                al = self.audio_heads[k](h).float()
                eos_logit = al[:, spec.audio_eos].clone()
                al[:, cs:] = float("-inf")
                if k == 0:  # only the first codebook decides where audio ends
                    al[:, spec.audio_eos] = eos_logit
                a = _sample(al, sc.audio_temperature, sc.audio_top_k)
                known = frames >= 0
                end = frames + d
                a = torch.where(known & (s == end), torch.full_like(a, spec.audio_eos), a)
                a = torch.where(known & (s > end), torch.full_like(a, spec.audio_pad), a)
                if s < d:
                    a = torch.full_like(a, spec.audio_bos)
                a = torch.where(is_vc, a, torch.full_like(a, spec.audio_pad))
                if k == 0:
                    frames = torch.where(~known & is_vc & (a == spec.audio_eos), torch.full_like(frames, s - d), frames)
                col.append(a)
            col = torch.stack(col, dim=1)  # (B, 1+K)
            columns.append(col)

            audio_done = (frames >= 0) & (s >= frames + spec.max_delay)
            # A finished VC sample stops emitting text while others in the batch continue.
            text_done |= is_vc & audio_done
            if bool(torch.where(is_vc, audio_done, text_done).all()):
                break
            attn = torch.cat([attn, torch.ones(B, 1, dtype=torch.bool, device=dev)], dim=1)
            last_pos = last_pos + 1
            hidden, past = self.backbone(self.embed_grid(col[:, :, None]), attn, last_pos[:, None], past, use_cache=True)
            h = hidden[:, -1]

        grid = torch.stack(columns, dim=2)  # (B, 1+K, S)
        S = grid.shape[2]
        results = []
        for i in range(B):
            text = grid[i, 0]
            eos = (text == spec.text_eos).nonzero()
            text = text[: eos[0, 0]] if len(eos) else text[text != spec.text_pad]
            codes = None
            if is_vc[i]:
                n = int(frames[i]) if frames[i] >= 0 else max(0, S - spec.max_delay)
                codes = undelay(grid[i, 1:], n, spec).clamp(max=cs - 1)
            results.append({"text_ids": text, "codes": codes})
        return results
