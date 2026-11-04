"""Train one StarVC stage.

    python -m starvc.training.train --config configs/train/stage1_asr.yaml \
        --set trainer.devices=1 optim.max_steps=100

Resumes from ``<run_dir>/checkpoints/last.ckpt`` if it exists. At the end,
writes ``<run_dir>/export`` (safetensors + config) for the next stage or inference.
"""

from __future__ import annotations

import argparse

import yaml


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    a = p.parse_args()

    from starvc.training.config import TrainConfig

    run(TrainConfig.from_yaml(a.config, a.set))


def run(cfg) -> None:
    import lightning as L
    from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
    from lightning.pytorch.loggers import TensorBoardLogger

    from starvc.training.module import StarVCLightning

    L.seed_everything(cfg.seed, workers=True)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

    t = cfg.trainer
    ckpt = ModelCheckpoint(
        dirpath=run_dir / "checkpoints", every_n_train_steps=t.ckpt_every_n_steps,
        save_top_k=t.keep_last, monitor="global_step", mode="max",
        filename="step{global_step:.0f}", auto_insert_metric_name=False, save_last="link",
        enable_version_counter=False,  # resume must overwrite last.ckpt, not add last-v1
    )
    trainer = L.Trainer(
        default_root_dir=run_dir,
        max_steps=cfg.optim.max_steps,
        precision=t.precision,
        devices=t.devices,
        strategy=t.strategy if t.devices not in (1, "1") else "auto",
        num_nodes=t.num_nodes,
        accumulate_grad_batches=t.accumulate_grad_batches,
        gradient_clip_val=cfg.optim.grad_clip,
        log_every_n_steps=t.log_every_n_steps,
        val_check_interval=t.val_check_interval,
        check_val_every_n_epoch=None,
        limit_val_batches=t.limit_val_batches,
        use_distributed_sampler=False,  # BucketBatchSampler shards by rank itself
        logger=TensorBoardLogger(run_dir, name="tb", version=""),
        callbacks=[ckpt, LearningRateMonitor("step")],
    )
    module = StarVCLightning(cfg)
    last = run_dir / "checkpoints" / "last.ckpt"
    trainer.fit(module, ckpt_path=str(last) if last.exists() else None)


if __name__ == "__main__":
    main()
