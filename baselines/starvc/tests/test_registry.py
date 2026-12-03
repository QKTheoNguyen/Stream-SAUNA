import pytest
import torch

from starvc import registry
from starvc.modules.base import SemanticEncoder


def test_unknown_name_lists_available():
    with pytest.raises(KeyError, match="dummy"):
        registry.build("semantic_encoder", {"name": "nope"})


def test_custom_module_swaps_in(cfg):
    """A user-registered causal encoder replaces the default by config only."""
    from starvc.model import StarVCModel

    @registry.register("semantic_encoder", "test_causal_conv")
    class CausalConv(SemanticEncoder):
        sample_rate, frame_rate, output_dim, causal = 16000, 25.0, 8, True

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(1, 8, kernel_size=640, stride=640)

        def forward(self, wav, lengths):
            return self.conv(wav[:, None]).transpose(1, 2), lengths // 640

    try:
        cfg.semantic_encoder = {"name": "test_causal_conv"}
        model = StarVCModel(cfg)
        assert model.semantic_encoder.causal
        assert model.semantic_adapter.up.in_features == 8
    finally:
        registry._REGISTRY["semantic_encoder"].pop("test_causal_conv")
