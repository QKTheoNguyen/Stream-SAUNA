"""Train one StarVC stage.

    python -m starvc.training.train --config baselines/starvc/configs/train/stage1_asr.yaml \
        --set trainer.devices=1 optim.max_steps=100

Resumes from ``<run_dir>/checkpoints/last.ckpt`` if it exists. At the end,
writes ``<run_dir>/export`` (safetensors + config) from the best validation
checkpoint, for the next stage or inference, and ``<run_dir>/export_last`` from
the final weights. Status, git state and the best checkpoint go to
``<run_dir>/meta.json``; on success the checkpoints are deleted unless
``trainer.keep_checkpoints``.

Refuses to resume a run whose saved config differs (see starvc.training.meta).
"""

from __future__ import annotations

import argparse
import os

import yaml


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    a = p.parse_args()

    from starvc.training.config import TrainConfig

    run(TrainConfig.from_yaml(a.config, a.set))


def run(cfg):
    """Train one stage; returns the LightningModule (final weights)."""
    import shutil

    import lightning as L
    import torch
    from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
    from lightning.pytorch.loggers import TensorBoardLogger

    from starvc.checkpoint import save_export
    from starvc.training import meta as M
    from starvc.training.module import StarVCLightning

    L.seed_everything(cfg.seed, workers=True)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    last = run_dir / "checkpoints" / "last.ckpt"
    resolved = cfg.resolved_dict()
    old = M.saved_config(run_dir)
    if old is not None and (last.exists() or M.read_meta(run_dir).get("status") == "done"):
        if diff := M.config_diff(old, resolved):
            raise RuntimeError(f"{run_dir} was trained with a different config ({', '.join(diff)}); use a new run name")
        if not last.exists():
            raise RuntimeError(f"{run_dir} is finished and its checkpoints were pruned; nothing to resume")
    rank0 = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0))) == 0
    if rank0:
        (run_dir / M.CONFIG).write_text(yaml.safe_dump(resolved, sort_keys=False))
        jobs = M.read_meta(run_dir).get("jobs", []) + [{"slurm_job": M.slurm_job(), "started": M.now()}]
        M.update_meta(
            run_dir, experiment=cfg.experiment, stage=cfg.name, description=cfg.description,
            status="running", git=M.git_state(run_dir), jobs=jobs,
        )

    t = cfg.trainer
    ckpt = ModelCheckpoint(
        dirpath=run_dir / "checkpoints", every_n_train_steps=t.ckpt_every_n_steps,
        save_top_k=t.keep_last, monitor="global_step", mode="max",
        filename="step{global_step:.0f}", auto_insert_metric_name=False, save_last="link",
        enable_version_counter=False,  # resume must overwrite last.ckpt, not add last-v1
    )
    callbacks = [ckpt, LearningRateMonitor("step")]
    best = None
    if cfg.data.val_packs:
        best = ModelCheckpoint(
            dirpath=run_dir / "checkpoints", monitor=t.monitor, mode="min", save_top_k=1,
            filename="best", auto_insert_metric_name=False, enable_version_counter=False,
        )
        callbacks.append(best)
        if t.early_stop_patience is not None:
            callbacks.append(EarlyStopping(t.monitor, min_delta=t.min_delta, patience=t.early_stop_patience, mode="min"))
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
        callbacks=callbacks,
    )
    module = StarVCLightning(cfg)
    try:
        trainer.fit(module, ckpt_path=str(last) if last.exists() else None)
    except Exception as e:
        if rank0:
            M.update_meta(run_dir, status="failed", error=f"{type(e).__name__}: {e}", ended=M.now())
        raise
    if trainer.interrupted:  # e.g. SIGUSR1 before a SLURM requeue: resumes later
        return module

    if trainer.is_global_zero:
        save_export(module.model, run_dir / "export_last")
        result = {"final_step": trainer.global_step, "stopped_early": trainer.global_step < cfg.optim.max_steps}
        if best is not None and best.best_model_path:
            ckpt_best = torch.load(best.best_model_path, map_location="cpu", weights_only=False)
            module.load_state_dict(ckpt_best["state_dict"], strict=False)  # frozen modules are not in checkpoints
            result |= {"monitor": t.monitor, "best_step": ckpt_best["global_step"], "best_value": float(best.best_model_score)}
            print(f"Exporting best checkpoint: {t.monitor}={result['best_value']:.4f} at step {result['best_step']}")
        save_export(module.model, run_dir / "export")
        if not t.keep_checkpoints:
            shutil.rmtree(run_dir / "checkpoints")
        M.update_meta(run_dir, status="done", ended=M.now(), result=result)
    return module


if __name__ == "__main__":
    main()
