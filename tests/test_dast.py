"""DAST scorer architecture, without downloading weights (needs speechbrain)."""

import pytest
import torch

pytest.importorskip("speechbrain")

from anonbench.eval.third_party.dast.ecapa import DualStreamECAPA, resample_tensor  # noqa: E402


@pytest.mark.parametrize("t", [7, 20, 50])
def test_resample_tensor_length(t):
    x = torch.randn(2, 3, t)
    y = resample_tensor(x, 20)
    assert y.shape == (2, 3, 20)
    if t == 20:
        assert torch.equal(x, y)


def test_resample_tensor_downsample_averages():
    x = torch.arange(6.0).view(1, 1, 6)
    assert resample_tensor(x, 3).flatten().tolist() == [0.5, 2.5, 4.5]


def test_dual_stream_ecapa_shape():
    model = DualStreamECAPA().eval()
    fbank = torch.randn(1, 101, 80)  # 1 s at 10 ms hop
    layers = torch.randn(24, 49, 1, 1024)  # WavLM: 24 layers, 20 ms frames, (L, T, B, C)
    with torch.no_grad():
        out = model(fbank, layers)
    assert out.shape == (1, 1, 192)


def test_presets_are_paper1():
    from anonbench.eval.dast import DEFAULT_PRESET, PRESETS

    assert DEFAULT_PRESET == "paper1_epoch4"
    assert set(PRESETS) == {"paper1_epoch2", "paper1_epoch4"}
