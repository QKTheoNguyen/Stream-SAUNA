from pathlib import Path

import pytest
import torch

from anonbench.testing import make_libritts_tar
from starvc.config import ModelConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def libritts_tar(tmp_path):
    return make_libritts_tar(tmp_path / "train_clean_toy.tar.gz")


@pytest.fixture
def cfg() -> ModelConfig:
    return ModelConfig.from_yaml(CONFIGS / "dummy.yaml")


@pytest.fixture
def model(cfg):
    from starvc.model import StarVCModel

    torch.manual_seed(0)
    return StarVCModel(cfg)


def make_batch(model, tasks, seconds=(1.0, 0.6)):
    sr = model.cfg.sample_rate
    g = torch.Generator().manual_seed(1)
    B = len(tasks)
    lens = torch.tensor([int(seconds[i % len(seconds)] * sr) for i in range(B)])
    wav = torch.randn(B, int(lens.max()), generator=g) * 0.1
    # The dummy codec runs at the model rate, so no resampling here.
    codes, code_lens = model.codec.encode(wav, lens)
    texts = ["hello world", "hi"]
    return {
        "tasks": tasks,
        "source_wav": wav,
        "source_lens": lens,
        "target_wav": wav.flip(0),
        "target_lens": lens.flip(0),
        "text_ids": [torch.tensor(model.tokenizer.encode(texts[i % 2])) for i in range(B)],
        "codes": [codes[i, :, : code_lens[i]] if t == "vc" else None for i, t in enumerate(tasks)],
    }
