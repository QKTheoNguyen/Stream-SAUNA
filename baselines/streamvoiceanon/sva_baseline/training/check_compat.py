"""Check that training-code weights load into the inference adapter unchanged.

    python -m sva_baseline.training.check_compat --out /tmp/compat --wav src.flac --ref ref.flac

1. Instantiate the training-side models from the vendored configs
   (``upstream_training``), load the pinned upstream weights into them strictly.
2. Export them the way ``sva_baseline.training.run`` does (safetensors).
3. Convert one utterance with the adapter using (a) the pinned files and
   (b) the exports, same seed. The outputs must be bit-identical.

Passing means a model trained by our driver is evaluated exactly as upstream
would run it. Needs a GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from sva_baseline.anonymizer import MAIN_CHECKPOINT, StreamVoiceAnon, load_state, pinned_file
from sva_baseline.training.run import VENDORED


def training_model(config_rel: str) -> torch.nn.Module:
    import hydra
    import yaml
    from omegaconf import DictConfig

    if str(VENDORED) not in sys.path:
        sys.path.insert(0, str(VENDORED))
    return hydra.utils.instantiate(DictConfig(yaml.safe_load((VENDORED / config_rel).read_text())))


def export_like_run(net: torch.nn.Module, path: Path) -> None:
    from safetensors.torch import save_file

    save_file({n: t.detach().cpu().clone().contiguous() for n, t in net.state_dict().items()}, str(path))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--wav", required=True, help="source utterance (any rate, mono)")
    p.add_argument("--ref", required=True, help="reference utterance")
    a = p.parse_args()
    import soundfile as sf
    import torchaudio.functional as AF

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    arvc = training_model("configs/hydra_arcs/vc/firefly_arvc_bsq_8192_delay0_8.yaml")
    from streamvoiceanonplus.artifacts import inference_state

    state, _ = inference_state(load_state(pinned_file(MAIN_CHECKPOINT)), "base")
    missing, unexpected = arvc.load_state_dict(state, strict=False)
    missing = [k for k in missing if not (".kv_cache." in k and k.endswith((".k_cache", ".v_cache")))]
    assert not missing and not unexpected, (missing, unexpected)
    export_like_run(arvc, out / "arvc.safetensors")
    print(f"arvc: {len(state)} tensors load into the training model", flush=True)

    enc = training_model("configs/hydra_arcs/speech_tokenizers/causal-encoder-lfq-8192.yaml")
    state = load_state(pinned_file("asr_s2s_bsq_8192_causal_down_whisper.pth"))
    missing, unexpected = enc.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    export_like_run(enc, out / "content_encoder.safetensors")
    print(f"content encoder: {len(state)} tensors load into the training model", flush=True)
    del arvc, enc

    def load(path):
        w, sr = sf.read(path, dtype="float32")
        w = w if w.ndim == 1 else w.mean(1)
        return AF.resample(torch.from_numpy(w), sr, StreamVoiceAnon.SAMPLE_RATE)

    src, ref = load(a.wav), load(a.ref)
    outs = {}
    for name, kw in {"pinned": {}, "exported": {"checkpoint": out / "arvc.safetensors",
                                               "content_encoder": out / "content_encoder.safetensors"}}.items():
        sva = StreamVoiceAnon.from_pretrained(**kw)
        sva.set_target(ref)
        outs[name] = sva.convert(src, seed_id="compat").numpy()
        del sva
        torch.cuda.empty_cache()
    same = outs["pinned"].shape == outs["exported"].shape and np.array_equal(outs["pinned"], outs["exported"])
    print(f"adapter output pinned vs exported: {'IDENTICAL' if same else 'DIFFERENT'} "
          f"({outs['pinned'].shape[0] / StreamVoiceAnon.SAMPLE_RATE:.2f} s)")
    if not same:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
