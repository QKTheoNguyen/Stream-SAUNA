import pytest
import torch
from conftest import make_batch

from starvc.config import SamplingConfig
from starvc.model import FROZEN


@pytest.mark.parametrize("tasks", [["vc", "vc"], ["asr", "asr"], ["asr", "vc"]])
def test_loss_is_finite(model, tasks):
    out = model(make_batch(model, tasks))
    assert torch.isfinite(out["loss"])
    assert ("vc_loss" in out) == ("vc" in tasks)
    assert ("asr_loss" in out) == ("asr" in tasks)


def test_asr_weight_combines_tasks(model):
    batch = make_batch(model, ["asr", "vc"])
    out = model(batch)
    model.cfg.loss.asr_weight = 0.2
    weighted = model(batch)["loss"]
    assert torch.allclose(weighted, 0.2 * out["asr_loss"] + 0.8 * out["vc_loss"], atol=1e-5)


def test_frozen_modules_get_no_grad(model):
    model.set_trainable(["semantic_adapter", "speaker_adapter", "lm"])
    model(make_batch(model, ["vc", "vc"]))["loss"].backward()
    for name in FROZEN:
        assert all(p.grad is None for p in getattr(model, name).parameters())
    assert model.speaker_adapter.net[0].weight.grad is not None
    assert model.audio_heads[0].weight.grad is not None
    assert all(not getattr(model, n).training for n in FROZEN)


def test_asr_stage_trains_no_speaker_adapter(model):
    model.set_trainable(["semantic_adapter", "lm"])
    model(make_batch(model, ["asr", "asr"]))["loss"].backward()
    assert model.speaker_adapter.net[0].weight.grad is None
    assert model.semantic_adapter.up.weight.grad is not None


def test_padding_does_not_change_loss(model):
    """A sample's loss must not depend on what else is in the batch."""
    model.eval()
    full = make_batch(model, ["vc", "vc"])
    loss_pair = model(full)
    first, second = ({k: v[sl] for k, v in full.items()} for sl in (slice(0, 1), slice(1, 2)))
    # A token-weighted mean over both samples lies between the per-sample values.
    lo, hi = sorted([model(first)["vc_text_loss"], model(second)["vc_text_loss"]])
    assert lo - 1e-5 <= loss_pair["vc_text_loss"] <= hi + 1e-5


def _prefixes(model, batch):
    model.eval()
    return model._conditions(batch)


def test_generate_shapes_and_termination(model):
    batch = make_batch(model, ["vc", "asr"])
    res = model.generate(_prefixes(model, batch), batch["tasks"])
    K = model.spec.num_codebooks
    assert res[0]["codes"].shape[0] == K
    assert res[0]["codes"].max() < model.spec.codebook_size
    assert res[1]["codes"] is None
    assert res[0]["text_ids"].dim() == 1


def test_generate_is_batch_invariant(model):
    """Greedy decode of a left-padded batch equals decoding each sample alone."""
    batch = make_batch(model, ["vc", "vc"])
    prefixes = _prefixes(model, batch)
    greedy = SamplingConfig(text_temperature=0, audio_temperature=0, max_steps=30)
    together = model.generate(prefixes, ["vc", "vc"], greedy)
    for i in range(2):
        alone = model.generate([prefixes[i]], ["vc"], greedy)[0]
        assert torch.equal(alone["text_ids"], together[i]["text_ids"])
        assert torch.equal(alone["codes"], together[i]["codes"])


def test_trainable_state_dict_excludes_frozen(model):
    keys = model.trainable_state_dict().keys()
    assert not any(k.split(".")[0] in FROZEN for k in keys)
    assert any(k.startswith("backbone.") for k in keys)
