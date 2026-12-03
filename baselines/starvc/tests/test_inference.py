import torch

from starvc.checkpoint import save_export
from starvc.inference import StarVC, load_pool, save_pool, split_on_silence


def _vc(model, tmp_path, with_pool=False):
    save_export(model, tmp_path / "export")
    if with_pool:
        save_pool(tmp_path / "export" / "speaker_pool.safetensors", {"a": torch.ones(16), "b": torch.zeros(16)})
    return StarVC.from_pretrained(tmp_path / "export", "cpu")


def test_convert_contract(model, tmp_path):
    vc = _vc(model, tmp_path)
    vc.model.cfg.sampling.audio_temperature = 0
    wav = torch.randn(int(0.8 * vc.SAMPLE_RATE)) * 0.1
    before = wav.clone()
    vc.set_target(torch.randn(vc.SAMPLE_RATE) * 0.1)
    out = vc.convert(wav)
    assert out.dim() == 1 and out.dtype == torch.float32
    assert torch.equal(wav, before)  # caller's tensor untouched
    assert isinstance(vc.last_text, str)
    assert vc.convert(wav[None]).shape == out.shape  # (1, time) accepted
    assert vc.resynthesize(wav).dim() == 1


def test_pool_roundtrip_and_selection(model, tmp_path):
    vc = _vc(model, tmp_path, with_pool=True)
    assert sorted(load_pool(tmp_path / "export" / "speaker_pool.safetensors")) == ["a", "b"]
    assert vc.set_target_from_pool("b") == "b"
    assert vc.set_target_from_pool("random", seed=1) in {"a", "b"}


def test_split_on_silence_cuts_in_quiet_part():
    loud = torch.ones(1000)
    wav = torch.cat([loud, torch.zeros(200), loud, loud])
    chunks = split_on_silence(wav, max_len=1500, search=600, frame=50)
    assert sum(c.numel() for c in chunks) == wav.numel()
    assert all(c.numel() <= 1500 for c in chunks)
    assert 1000 <= chunks[0].numel() <= 1200


def test_inference_does_not_import_training():
    import subprocess
    import sys

    code = "import sys, starvc.inference; print(any(m.startswith(('lightning', 'starvc.training')) for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False"
