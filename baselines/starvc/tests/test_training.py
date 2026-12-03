from pathlib import Path

import pytest
import torch

from starvc.checkpoint import load_export, save_export
from starvc.training.sampler import BucketBatchSampler

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

pytest.importorskip("lightning")


def test_sampler_budget_and_sharding():
    lengths = [((i * 37) % 100 + 1) * 10 for i in range(500)]
    full = list(BucketBatchSampler(lengths, max_samples=2000, bucket_size=64, seed=3))
    for b in full:
        assert max(lengths[i] for i in b) * len(b) <= 2000 or len(b) == 1
    assert sorted(i for b in full for i in b) == list(range(500))

    shards = [list(BucketBatchSampler(lengths, 2000, 64, seed=3, rank=r, world_size=3)) for r in range(3)]
    assert len({len(s) for s in shards}) == 1  # ranks stay in step
    seen = [i for s in shards for b in s for i in b]
    assert len(seen) == len(set(seen))


def test_sampler_epochs_differ():
    s = BucketBatchSampler(list(range(1, 200)), max_samples=500, seed=0)
    first = list(s)
    s.set_epoch(1)
    assert list(s) != first


def test_export_roundtrip(model, tmp_path):
    with torch.no_grad():
        model.audio_heads[0].weight.add_(1.0)
    save_export(model, tmp_path / "export")
    loaded = load_export(tmp_path / "export")
    assert torch.equal(loaded.audio_heads[0].weight, model.audio_heads[0].weight)
    assert torch.equal(loaded.speaker_adapter.net[0].weight, model.speaker_adapter.net[0].weight)


def test_init_skip_allows_new_speaker_encoder_size(model, cfg, tmp_path):
    from starvc.checkpoint import load_trainable
    from starvc.model import StarVCModel

    save_export(model, tmp_path / "export")
    cfg.speaker_encoder["output_dim"] = 24  # other encoder size -> adapter shape changes
    other = StarVCModel(cfg)
    with pytest.raises(RuntimeError):
        load_trainable(other, tmp_path / "export" / "model.safetensors")
    fresh = other.speaker_adapter.net[0].weight.clone()
    load_trainable(other, tmp_path / "export" / "model.safetensors", skip=["speaker_adapter"])
    assert torch.equal(other.speaker_adapter.net[0].weight, fresh)
    assert torch.equal(other.audio_heads[0].weight, model.audio_heads[0].weight)


@pytest.fixture
def stage(libritts_tar, tmp_path, cfg):
    """Builds a tiny TrainConfig on a packed toy corpus with cached features."""
    from starvc.data.extract import extract
    from anonbench.data.pack import pack_libritts
    from anonbench.data.packed import PackedCorpus
    from starvc.training.config import TrainConfig

    pack = tmp_path / "pack"
    pack_libritts(libritts_tar, pack, max_seconds=2.0)
    corpus = PackedCorpus(pack)
    for role in ("codec", "speaker_encoder"):
        extract(corpus, role, getattr(cfg, role), "cpu")

    def make(name, overrides):
        cfg_path = tmp_path / f"{name}.yaml"
        cfg_path.write_text(f"name: {name}\nmodel: {CONFIGS / 'dummy.yaml'}\n")
        common = [
            f"output_dir={tmp_path / 'runs'}", f"data.train_packs=[{pack}]", f"data.val_packs=[{pack}]",
            "data.num_workers=0", "data.max_batch_seconds=2.0", "trainer.precision=32", "trainer.devices=1",
            "trainer.val_check_interval=2", "trainer.limit_val_batches=1", "trainer.ckpt_every_n_steps=2",
            "trainer.log_every_n_steps=1", "optim.warmup_steps=1",
        ]
        return TrainConfig.from_yaml(cfg_path, common + overrides)

    return make


def test_train_two_stages_and_resume(stage):
    from starvc.training.train import run

    keep = "trainer.keep_checkpoints=true"
    asr = stage("asr", ["optim.max_steps=4", "stage.asr_prob=1.0", "stage.trainable=[semantic_adapter,lm]", keep])
    run(asr)
    assert (asr.run_dir / "export" / "model.safetensors").exists()
    assert (asr.run_dir / "export_last" / "model.safetensors").exists()
    assert (asr.run_dir / "checkpoints" / "best.ckpt").exists()
    ckpt = torch.load(asr.run_dir / "checkpoints" / "last.ckpt", weights_only=False)
    assert not any(k.startswith("model.codec.") for k in ckpt["state_dict"])

    vc = stage("vc", ["optim.max_steps=2", f"init_from={asr.run_dir / 'export'}", keep])
    run(vc)
    # Resume: raising max_steps continues from last.ckpt instead of restarting.
    vc.optim.max_steps = 4
    run(vc)
    ckpts = vc.run_dir / "checkpoints"
    listing = {f.name: (f.readlink().name if f.is_symlink() else torch.load(f, weights_only=False)["global_step"]) for f in ckpts.iterdir()}
    assert torch.load(ckpts / "last.ckpt", weights_only=False)["global_step"] == 4, listing


def test_early_stop_and_plateau(stage):
    from starvc.training.train import run

    # min_delta=1e3: no validation round counts as an improvement after the first.
    cfg = stage("es", [
        "optim.max_steps=20", "stage.asr_prob=1.0", "stage.trainable=[semantic_adapter,lm]",
        "optim.schedule=plateau", "optim.plateau_patience=1", "optim.plateau_factor=0.5",
        "trainer.min_delta=1000", "trainer.early_stop_patience=1",
    ])
    module = run(cfg)
    assert module.global_step == 4  # validations at steps 2 and 4, stopped after the second
    assert module.lr_scale == 0.5
    assert (cfg.run_dir / "export" / "model.safetensors").exists()

    from starvc.training.meta import read_meta

    meta = read_meta(cfg.run_dir)
    assert meta["status"] == "done" and meta["result"]["stopped_early"]
    assert meta["result"]["best_step"] in (2, 4) and meta["git"]["commit"]
    assert not (cfg.run_dir / "checkpoints").exists()  # pruned after success
    with pytest.raises(RuntimeError, match="pruned"):
        run(cfg)
    cfg.optim.lr = 1.0
    with pytest.raises(RuntimeError, match="different config"):
        run(cfg)


def test_config_expands_env(tmp_path, monkeypatch):
    from starvc.training.config import TrainConfig

    path = tmp_path / "c.yaml"
    path.write_text("name: s\nmodel: baselines/starvc/configs/dummy.yaml\ndata:\n  train_packs:\n    - ${STARVC_DATA}/packs/a\n")
    monkeypatch.setenv("STARVC_DATA", "/data")
    cfg = TrainConfig.from_yaml(path)
    assert cfg.data.train_packs == ["/data/packs/a"]
    assert str(cfg.run_dir) == "/data/runs/s"
    monkeypatch.delenv("STARVC_DATA")
    with pytest.raises(KeyError, match="STARVC_DATA"):
        TrainConfig.from_yaml(path)


def test_config_diff_tolerates_added_keys():
    from starvc.training.meta import config_diff

    old = {"stage": {"parallel_prob": 0.5}}
    assert config_diff(old, {"stage": {"parallel_prob": 0.5, "parallel_side": "source"}}) == []
    assert config_diff(old, {"stage": {"parallel_prob": 0.5, "parallel_side": "target"}}) == ["stage.parallel_side"]
