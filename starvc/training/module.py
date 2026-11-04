"""LightningModule wrapping StarVCModel for the three training stages."""

from __future__ import annotations

import math

import lightning as L
import torch
from torch.utils.data import DataLoader

from starvc.checkpoint import load_trainable, save_export
from starvc.data.dataset import StarVCDataset, collate
from starvc.model import FROZEN, StarVCModel
from starvc.training.config import TrainConfig
from starvc.training.sampler import BucketBatchSampler


class StarVCLightning(L.LightningModule):
    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        model_cfg = cfg.model_config()
        model_cfg.loss.asr_weight = cfg.stage.asr_weight
        self.model = StarVCModel(model_cfg)
        if cfg.init_from:
            load_trainable(self.model, f"{cfg.init_from}/model.safetensors")
        self.model.set_trainable(cfg.stage.trainable)
        # Checkpoints omit the frozen pretrained modules (see on_save_checkpoint).
        self.strict_loading = False
        self.save_hyperparameters({"train": cfg.to_dict(), "model": model_cfg.to_dict()})

    # ----------------------------------------------------------------- steps

    def _step(self, batch, prefix: str):
        out = self.model(batch)
        is_train = prefix == "train"
        self.log_dict(
            {f"{prefix}/{k}": v for k, v in out.items()},
            batch_size=len(batch["tasks"]),
            on_step=is_train,
            on_epoch=not is_train,
            sync_dist=not is_train,
        )
        if is_train:
            # Monitored by ModelCheckpoint to keep the newest k checkpoints.
            self.log("global_step", float(self.global_step), on_step=True)
            self.log("train/audio_seconds", batch["source_lens"].sum().float() / self.model.cfg.sample_rate, on_step=True)
        return out["loss"]

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    # ------------------------------------------------------------- optimizer

    def configure_optimizers(self):
        o = self.cfg.optim
        decay, no_decay = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim < 2 or "norm" in name else decay).append(p)
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": o.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=o.lr, betas=tuple(o.betas),  # not fused: Lightning AMP forbids clipping with it
        )

        def lr_lambda(step: int) -> float:
            if step < o.warmup_steps:
                return (step + 1) / o.warmup_steps
            t = min(1.0, (step - o.warmup_steps) / max(1, o.max_steps - o.warmup_steps))
            return o.min_lr_ratio + (1 - o.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    # ------------------------------------------------------------------ data

    def _loader(self, packs, train: bool) -> DataLoader:
        d = self.cfg.data
        ds = StarVCDataset(packs, self.model.cfg, self.model.tokenizer, asr_prob=self.cfg.stage.asr_prob, seed=self.cfg.seed)
        sampler = BucketBatchSampler(
            [ds.num_samples(i) for i in range(len(ds))],
            max_samples=int(d.max_batch_seconds * self.model.cfg.sample_rate),
            bucket_size=d.bucket_size,
            shuffle=train,
            seed=self.cfg.seed,
            rank=self.global_rank,
            world_size=self.trainer.world_size,
        )
        return DataLoader(
            ds, batch_sampler=sampler, collate_fn=collate, num_workers=d.num_workers,
            pin_memory=True, persistent_workers=d.num_workers > 0,
        )

    def train_dataloader(self):
        return self._loader(self.cfg.data.train_packs, train=True)

    def val_dataloader(self):
        return self._loader(self.cfg.data.val_packs, train=False) if self.cfg.data.val_packs else []

    # ----------------------------------------------------------- checkpoints

    def on_save_checkpoint(self, checkpoint):
        # Frozen pretrained modules are rebuilt from the hub; don't store them.
        checkpoint["state_dict"] = {
            k: v for k, v in checkpoint["state_dict"].items() if k.split(".")[1] not in FROZEN
        }

    def on_train_end(self):
        if self.trainer.is_global_zero:
            save_export(self.model, self.cfg.run_dir / "export")
