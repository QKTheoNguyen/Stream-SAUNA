import torch

from starvc.sequence import StreamSpec, build_grid, undelay

SPEC = StreamSpec(codebook_size=16, delays=(1, 2, 3), text_eos=100, text_pad=101)


def test_grid_layout_and_roundtrip():
    text = torch.tensor([5, 6])
    codes = torch.arange(3 * 4).reshape(3, 4) % 16
    grid, mask = build_grid(text, codes, SPEC)

    assert grid.shape == (4, 4 + 3 + 1)
    assert grid[0].tolist() == [5, 6, 100] + [101] * 5
    assert mask[0].tolist() == [True] * 3 + [False] * 5
    # Codebook k starts after its delay, ends with EOS, then PAD.
    assert grid[1].tolist() == [SPEC.audio_bos] + codes[0].tolist() + [SPEC.audio_eos] + [SPEC.audio_pad] * 2
    assert grid[3, :3].tolist() == [SPEC.audio_bos] * 3
    assert grid[3, 7] == SPEC.audio_eos
    assert mask[3].tolist() == [False] * 3 + [True] * 5
    assert torch.equal(undelay(grid[1:], 4, SPEC), codes)


def test_text_longer_than_audio_extends_grid():
    text = torch.arange(20)
    codes = torch.zeros(3, 2, dtype=torch.long)
    grid, _ = build_grid(text, codes, SPEC)
    assert grid.shape[1] == 21
    assert torch.equal(undelay(grid[1:], 2, SPEC), codes)


def test_text_only_grid():
    grid, mask = build_grid(torch.tensor([1, 2, 3]), None, SPEC)
    assert grid.shape == (4, 4)
    assert (grid[1:] == SPEC.audio_pad).all()
    assert not mask[1:].any()
