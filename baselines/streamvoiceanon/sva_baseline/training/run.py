"""Train StreamVoiceAnon on anonbench packs with upstream's trainers.

    accelerate launch --multi_gpu --num_processes 4 --mixed_precision bf16 \
        -m sva_baseline.training.run --stage asr  --run-dir $R/sva-librittsr/asr ...
    accelerate launch ... -m sva_baseline.training.run --stage arvc --run-dir $R/sva-librittsr/arvc \
        --content-encoder $R/sva-librittsr/asr/export/content_encoder.safetensors ...

Stages (upstream ``trainers/``, vendored unmodified in ``upstream_training/``):
  asr   content encoder + auxiliary ASR head (text loss + L1 to frozen w2v-BERT 2.0 layer 17)
  arvc  dual-AR voice-conversion model on frozen content tokens, Firefly codes,
        CAMPPlus and Spark speaker vectors (all from the same clip)

What this driver adds around upstream's ``_process_batch`` (the training step
itself is upstream's code, untouched):
  * data from packs (``sva_baseline.training.data``), sharded per rank/worker
  * validation loss on a fixed dev subset every ``--val-every`` steps (main process)
  * ``export/`` (safetensors) of the best validation step, loadable by
    ``StreamVoiceAnon.from_pretrained(checkpoint=..., content_encoder=...)``
  * early stopping after ``--patience`` validations without improvement, a
    ``--max-steps`` cap, resume from ``last.pt``
  * ``meta.json``: status, git commit, best step/loss, GPU-hours
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

VENDORED = Path(__file__).resolve().parents[2] / "upstream_training"
STAGES = {
    "asr": ("trainers.asr_trainer", "ASRTrainer", "configs/config_asr_bsq_8192.yaml"),
    "arvc": ("trainers.arvc_trainer", "ARVCTrainer", "configs/config_firefly_arvcasr_8192_delay0_8.yaml"),
}
# Keys that may change between a run and its resume without invalidating it.
RESUMABLE = {"max_steps", "num_workers"}


# --------------------------------------------------------------------- config

def resolve_config(stage: str, run_dir: Path, a: argparse.Namespace) -> dict[str, Any]:
    """Upstream YAML with absolute paths, pinned helper weights and our settings."""
    from sva_baseline.anonymizer import load_state, pinned_file

    cfg = yaml.safe_load((VENDORED / STAGES[stage][2]).read_text())
    for section in cfg.values():
        if isinstance(section, dict) and "config_path" in section:
            section["config_path"] = str(VENDORED / section["config_path"])
            if "checkpoint_path" in section:
                section["checkpoint_path"] = str(pinned_file(Path(section["checkpoint_path"]).name))
    if stage == "arvc" and a.content_encoder:
        # Upstream's trainer loads a torch file; convert our safetensors export once.
        pt = run_dir / "content_encoder.pt"
        if not pt.exists():
            torch.save(load_state(a.content_encoder), pt)
        cfg["speech_tokenizer"]["checkpoint_path"] = str(pt)
    cfg["log_dir"] = str(run_dir / "upstream")
    cfg["batch_size"] = a.batch_size  # per GPU: each rank has its own loader
    cfg["num_workers"] = a.num_workers
    cfg["pretrained_model"] = ""
    cfg["load_only_params"] = False
    cfg["save_interval"] = 10**12  # checkpoints are written by this driver
    cfg["log_prediction_interval"] = a.val_every
    if a.lr is not None:
        cfg["optimizer_params"]["lr"] = a.lr
    cfg["sauna"] = {
        "stage": stage, "train_packs": a.train_packs, "val_pack": a.val_pack, "val_utts": a.val_utts,
        "content_encoder": a.content_encoder, "max_steps": a.max_steps, "val_every": a.val_every,
        "patience": a.patience, "seed": a.seed, "num_workers": a.num_workers, "train_limit": a.train_limit,
    }
    return cfg


def _comparable(cfg: dict[str, Any]) -> dict[str, Any]:
    c = json.loads(json.dumps(cfg))
    for k in RESUMABLE:
        c["sauna"].pop(k, None)
    c.pop("num_workers", None)
    return c


def git_state() -> dict[str, Any]:
    repo = Path(__file__).resolve().parents[3]
    run = lambda *cmd: subprocess.run(["git", "-C", str(repo), *cmd], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


# -------------------------------------------------------------------- trainer

def make_trainer(stage: str, config_path: Path, run_dir: Path, a: argparse.Namespace):
    sys.path.insert(0, str(VENDORED))
    module = importlib.import_module(STAGES[stage][0])
    base = getattr(module, STAGES[stage][1])
    from sva_baseline.training.data import build_pack_dataloader

    def build_train_loader(**_upstream_kwargs):
        # Replaces upstream's Emilia stream; upstream's kwargs (batch size,
        # workers, epoch) are taken from our resolved config instead.
        return None  # built in train(), once the resume epoch is known

    module.build_dataloader = build_train_loader

    class Trainer(base):
        def __init__(self):
            self.run_dir = run_dir
            self.args = a
            super().__init__(str(config_path), 0, a.mixed_precision)

        # ---- models as plain modules (no DDP wrapper)
        def nets(self) -> dict[str, torch.nn.Module]:
            unwrap = self.accelerator.unwrap_model
            if stage == "asr":
                return {"encoder": unwrap(self.encoder_model), "asr_head": unwrap(self.asr_head_model)}
            return {"model": unwrap(self.model)}

        # ---- resume
        def _load_checkpoint(self):
            self.iters, self.start_epoch = 0, 0
            self.best_val, self.best_step, self.bad_evals, self.gpu_seconds = float("inf"), 0, 0, 0.0
            last = self.run_dir / "last.pt"
            if not last.exists():
                return
            ckpt = torch.load(last, map_location="cpu", weights_only=False)  # our own file
            for name, net in self.nets().items():
                net.load_state_dict(ckpt["nets"][name])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.scheduler.load_state_dict(ckpt["scheduler"])
            self.iters, self.start_epoch = ckpt["iters"], ckpt["epoch"]
            self.best_val, self.best_step = ckpt["best_val"], ckpt["best_step"]
            self.bad_evals, self.gpu_seconds = ckpt["bad_evals"], ckpt["gpu_seconds"]
            if self.accelerator.is_main_process:
                print(f"resumed at step {self.iters} (best {self.best_val:.4f} @ {self.best_step})", flush=True)

        def _save_checkpoint(self, epoch):  # upstream's periodic save: replaced by save_last()
            pass

        def _log_predictions(self, **kw):
            # Upstream (arvc) generates audio for the whole batch to TensorBoard;
            # keep two samples and skip step 0.
            if self.iters > 0:
                super()._log_predictions(**{k: v[:2] for k, v in kw.items()})

        def save_last(self, epoch: int) -> None:
            tmp = self.run_dir / "last.pt.tmp"
            torch.save({
                "nets": {k: v.state_dict() for k, v in self.nets().items()},
                "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                "iters": self.iters, "epoch": epoch, "best_val": self.best_val, "best_step": self.best_step,
                "bad_evals": self.bad_evals, "gpu_seconds": self.gpu_seconds,
            }, tmp)
            tmp.replace(self.run_dir / "last.pt")

        def export(self, val: dict[str, float]) -> None:
            from safetensors.torch import save_file

            out = self.run_dir / "export"
            out.mkdir(exist_ok=True)
            names = {"encoder": "content_encoder", "asr_head": "asr_head", "model": "arvc"}
            for k, net in self.nets().items():
                # clone(): safetensors refuses tensors that share memory (tied weights)
                state = {n: t.detach().cpu().clone().contiguous() for n, t in net.state_dict().items()}
                save_file(state, str(out / f"{names[k]}.safetensors"))
            (out / "info.json").write_text(json.dumps({
                "stage": stage, "step": self.iters, "val": val, "upstream_commit": UPSTREAM_COMMIT,
                "config": str(config_path),
            }, indent=1))

        # ---- validation (same forward as upstream's _process_batch, no backward)
        @torch.no_grad()
        def val_losses(self, batch) -> dict[str, float]:
            import torch.nn.functional as F
            import torchaudio

            batch = [b.to(self.device, non_blocking=True) if b is not None else b for b in batch[1:]]
            texts, text_lens, mels, mel_lens, langs, waves, wave_lens = batch
            waves_16k = torchaudio.functional.resample(waves, self.sr, 16000)
            lens_16k = (wave_lens.float() * 16000 / self.sr).long()
            nets = self.nets()
            with self.accelerator.autocast():
                if stage == "arvc":
                    audio_codes, _, _, _ = self.wav2target_fn(waves, wave_lens)
                    codes, feature_lens = self.speech_tokenizer.encode(waves, wave_lens)
                    codes = codes.squeeze(0)
                    lc, ls, _, _ = nets["model"](
                        x_lens=feature_lens, condition=codes, base_target=codes, target=audio_codes,
                        style_vectors=self.calculate_style_vec(waves_16k, lens_16k),
                        timbre_latents=self.calculate_timbre_latent(waves_16k, lens_16k),
                    )
                    p = self.loss_params
                    return {"loss": float(p["codebook_loss_weight"] * lc + p["semantic_loss_weight"] * ls),
                            "codebook": float(lc), "semantic": float(ls)}
                feat = self.wav2vec_model(waves_16k, lens_16k)
                feat_lens = (lens_16k.float() / 320).long()
                mask = torch.arange(feat.size(2), device=waves.device)[None] < feat_lens[:, None]
                pred, vq = nets["encoder"](x=waves, x_lens=wave_lens, target_len=feat.size(-1),
                                           g=self.calculate_style_vec(waves_16k, lens_16k).unsqueeze(2))
                s2s = nets["asr_head"](x=vq.latents.mT, x_lens=wave_lens // self.hop_length // 4,
                                       text=texts, text_lens=text_lens)
                l1 = F.l1_loss(pred.mT[mask], feat.mT[mask])
                p = self.loss_params
                return {"loss": float(p["s2s_loss_weight"] * s2s + p["l1_loss_weight"] * l1),
                        "s2s": float(s2s), "l1": float(l1)}

        def validate(self) -> dict[str, float]:
            for net in self.nets().values():
                net.eval()
            totals: dict[str, float] = {}
            n = 0
            with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
                torch.manual_seed(self.args.seed)
                for batch in self.val_loader:
                    for k, v in self.val_losses(batch).items():
                        totals[k] = totals.get(k, 0.0) + v * len(batch[0])
                    n += len(batch[0])
            for net in self.nets().values():
                net.train()
            return {k: v / n for k, v in totals.items()}

        # ---- loop
        def train(self):
            from accelerate.utils import broadcast

            acc, a = self.accelerator, self.args
            from anonbench.data.packed import PackedCorpus

            world = acc.num_processes
            train_size = a.train_limit or sum(len(PackedCorpus(p)) for p in a.train_packs)
            per_epoch = max(train_size // (self.batch_size * world), 1)
            loader = build_pack_dataloader(
                a.train_packs, batch_size=self.batch_size, preprocess_params=self.preprocess_params,
                rank=acc.process_index, world_size=world, num_workers=a.num_workers,
                epoch=self.iters // per_epoch, seed=a.seed, train=True, limit=a.train_limit,
            )
            if acc.is_main_process:
                self.val_loader = build_pack_dataloader(
                    [a.val_pack], batch_size=self.batch_size, preprocess_params=self.preprocess_params,
                    num_workers=2, seed=a.seed, train=False, limit=a.val_utts,
                )
            status = "running"
            t_last = time.time()
            if acc.is_main_process:
                write_meta(self.run_dir, status=status, step=self.iters, best=self.best_val,
                           best_step=self.best_step, gpu_hours=self.gpu_seconds / 3600, world_size=world)
            if self.iters >= a.max_steps:
                status = "done"
            for i, batch in enumerate(loader):
                if status != "running":
                    break
                self._process_batch(self.iters // per_epoch, i, batch)
                if self.iters % a.val_every and self.iters < a.max_steps:
                    continue
                now = time.time()
                self.gpu_seconds += (now - t_last) * world
                t_last = now
                stop = torch.zeros(1, device=self.device)
                if acc.is_main_process:
                    val = self.validate()
                    for k, v in val.items():
                        self.writer.add_scalar(f"val/{k}", v, self.iters)
                    improved = val["loss"] < self.best_val
                    if improved:
                        self.best_val, self.best_step, self.bad_evals = val["loss"], self.iters, 0
                        self.export(val)
                    else:
                        self.bad_evals += 1
                    self.save_last(self.iters // per_epoch)
                    print(f"[val] step {self.iters} loss {val['loss']:.4f} "
                          f"(best {self.best_val:.4f} @ {self.best_step}, {self.bad_evals}/{a.patience})", flush=True)
                    if self.bad_evals >= a.patience:
                        stop[0] = 2
                    elif self.iters >= a.max_steps:
                        stop[0] = 1
                    write_meta(self.run_dir, status="running", step=self.iters, best=self.best_val,
                               best_step=self.best_step, gpu_hours=self.gpu_seconds / 3600, world_size=world)
                stop = broadcast(stop)
                acc.wait_for_everyone()
                if stop.item() == 2:
                    status = "early_stopped"
                elif stop.item() == 1:
                    status = "done"
            if acc.is_main_process:
                write_meta(self.run_dir, status=status, step=self.iters, best=self.best_val,
                           best_step=self.best_step, gpu_hours=self.gpu_seconds / 3600, world_size=world)
                print(f"finished: {status} at step {self.iters}; best {self.best_val:.4f} @ {self.best_step}", flush=True)

    return Trainer()


UPSTREAM_COMMIT = ""


def write_meta(run_dir: Path, **fields: Any) -> None:
    path = run_dir / "meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    meta.update(fields)
    meta["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    path.write_text(json.dumps(meta, indent=1))


def main() -> None:
    global UPSTREAM_COMMIT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=sorted(STAGES))
    p.add_argument("--run-dir", required=True)
    p.add_argument("--train-packs", nargs="+", required=True)
    p.add_argument("--val-pack", required=True)
    p.add_argument("--val-utts", type=int, default=400, help="fixed random dev subset used for validation")
    p.add_argument("--content-encoder", default=None, help="arvc: content encoder weights (default: pinned upstream)")
    p.add_argument("--batch-size", type=int, default=16, help="per GPU")
    p.add_argument("--max-steps", type=int, default=100_000)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=None, help="default: upstream (1e-4)")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mixed-precision", default="bf16")
    p.add_argument("--train-limit", type=int, default=None, help="train on a fixed random subset (smoke/overfit tests)")
    a = p.parse_args()

    from accelerate import PartialState

    from sva_baseline.anonymizer import UPSTREAM

    UPSTREAM_COMMIT = UPSTREAM["commit"]
    state = PartialState()
    run_dir = Path(a.run_dir).resolve()
    config_path = run_dir / "train_config.yaml"
    if state.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = resolve_config(a.stage, run_dir, a)
        if config_path.exists():
            old = yaml.safe_load(config_path.read_text())
            if _comparable(old) != _comparable(cfg):
                raise SystemExit(f"{config_path} differs from this launch; use a new --run-dir")
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        if not (run_dir / "meta.json").exists():
            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            write_meta(run_dir, stage=a.stage, argv=sys.argv, git=git_state(), upstream_commit=UPSTREAM_COMMIT, gpu=gpu,
                       slurm_job=os.environ.get("SLURM_JOB_ID"), started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    state.wait_for_everyone()
    torch.manual_seed(a.seed)
    make_trainer(a.stage, config_path, run_dir, a).train()


if __name__ == "__main__":
    main()
