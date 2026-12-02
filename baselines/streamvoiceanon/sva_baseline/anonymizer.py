"""StreamVoiceAnon (base) behind the same inference contract as ``starvc.inference.StarVC``.

    from sva_baseline import StreamVoiceAnon
    sva = StreamVoiceAnon.from_pretrained()                 # pinned upstream weights
    sva = StreamVoiceAnon.from_pretrained(checkpoint=".../export/arvc.safetensors",
                                          content_encoder=".../export/content_encoder.safetensors")
    sva.set_target(ref_wav)                                 # mono (time,) at SAMPLE_RATE
    out = sva.convert(src_wav, seed_id="utt-001")           # mono (time,) at SAMPLE_RATE

Inference runs upstream's own simulated-streaming path
(``_native.base.evaluations.infer_arvc.InferenceWrapper.stream_infer``) with
upstream's evaluation protocol (``resources/protocol.json``: 2-frame delay,
3-frame chunks, alpha 0.9 speaker-vector noise mixing, per-utterance seeds).
Upstream's high-level engine is not used: it only accepts the pinned
checkpoint hashes, so it cannot load our LibriTTS-R retrained weights.

Needs a CUDA GPU (upstream's decode path autocasts on CUDA).
"""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import torch

UPSTREAM: dict[str, str] = json.loads(resources.files("sva_baseline").joinpath("upstream.json").read_text())

# Role -> (upstream config yaml, pinned weight file in the HF repo).
HELPERS = {
    "style_encoder": ("campplus.yaml", "campplus_cn_common.bin"),
    "speech_tokenizer": ("causal-encoder-lfq-8192.yaml", "asr_s2s_bsq_8192_causal_down_whisper.pth"),
    "firefly": ("firefly_gan_vq.yaml", "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"),
    "timbre_encoder": ("sparktts_speaker_encoder.yaml", "spark_speaker_encoder.pth"),
}
MAIN_CHECKPOINT = "dual_ar_delay_0_8.pth"
MODEL_YAML = "firefly_arvc_bsq_8192_delay0_8.yaml"
STREAM_KEYS = ("delay", "encode_window_frames", "decode_window_frames", "max_prompt_frames",
               "max_seq_frames", "buffer_frames", "decode_chunk_frames", "alpha")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pinned_file(filename: str) -> Path:
    """Download one pinned upstream weight file (HF cache) and check its sha256."""
    from huggingface_hub import hf_hub_download
    from streamvoiceanonplus.catalog import read

    expected = {a["filename"]: a["sha256"] for a in read("components.json")["assets"]}
    path = Path(hf_hub_download(UPSTREAM["weights_repository"], filename, revision=UPSTREAM["weights_revision"]))
    if _sha256(path) != expected[filename]:
        raise RuntimeError(f"{filename}: sha256 does not match the upstream pin")
    return path


def load_state(path: str | Path) -> dict[str, torch.Tensor]:
    """State dict from safetensors, a plain tensor dict, or a pinned upstream research checkpoint."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Upstream research checkpoints pickle extra state; load them only when
        # the file is byte-identical to the pinned release.
        from streamvoiceanonplus.catalog import read

        pinned = {a["sha256"] for a in read("components.json")["assets"]}
        if _sha256(path) not in pinned:
            raise
        raw = torch.load(path, map_location="cpu", weights_only=False)
    raw = raw.get("net", raw)
    return {k.removeprefix("module."): v for k, v in raw.items()}


class StreamVoiceAnon:
    SAMPLE_RATE = 44100
    SAMPLES_PER_FRAME = 2048

    def __init__(self, wrapper: Any, protocol: dict[str, Any], info: dict[str, Any]):
        self.wrapper = wrapper
        self.protocol = protocol
        self.info = info
        self.target: np.ndarray | None = None
        self._tmp = tempfile.TemporaryDirectory(prefix="sva-")

    # ---------------------------------------------------------------- loading

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path | None = None,
        content_encoder: str | Path | None = None,
        *,
        compile_ar: bool = False,
        **protocol_overrides: Any,
    ) -> "StreamVoiceAnon":
        """Base StreamVoiceAnon. ``checkpoint`` / ``content_encoder`` replace the
        pinned voice-conversion model / content encoder (e.g. our retrained ones);
        the frozen helpers (Firefly, CAMPPlus, Spark) are always the pinned files."""
        import yaml
        from streamvoiceanonplus._helper_loading import StrictHelpers
        from streamvoiceanonplus._native.base.evaluations import infer_arvc
        from streamvoiceanonplus.artifacts import inference_state
        from streamvoiceanonplus.catalog import RESOURCES, read

        if not torch.cuda.is_available():
            raise RuntimeError("StreamVoiceAnon inference needs a CUDA GPU")
        protocol = {k: read("protocol.json")[k] for k in STREAM_KEYS}
        unknown = set(protocol_overrides) - set(STREAM_KEYS)
        if unknown:
            raise ValueError(f"unknown protocol keys {sorted(unknown)}; allowed: {STREAM_KEYS}")
        protocol.update(protocol_overrides)

        main = Path(checkpoint) if checkpoint else pinned_file(MAIN_CHECKPOINT)
        cfg_dir = RESOURCES / "configs" / "base"
        config: dict[str, Any] = {
            "preprocess_params": {"sr": cls.SAMPLE_RATE, "f0_enabled": False},
            "post_training_type": None, "use_spk_embedding": True, "emotion_loss_params": None,
            "model_params": {"config_path": str(cfg_dir / MODEL_YAML)},
        }
        tmp = tempfile.TemporaryDirectory(prefix="sva-config-")
        for role, (yaml_name, weight) in HELPERS.items():
            if role == "speech_tokenizer" and content_encoder:
                # Upstream's helper loader reads a torch file; convert safetensors once.
                path = Path(tmp.name) / "content_encoder.pt"
                torch.save(load_state(content_encoder), path)
            else:
                path = pinned_file(weight)
            config[role] = {"config_path": str(cfg_dir / yaml_name), "checkpoint_path": str(path)}
        config_path = Path(tmp.name) / "inference.yaml"
        config_path.write_text(yaml.safe_dump(config))

        class Wrapper(StrictHelpers, infer_arvc.InferenceWrapper):
            def _load_checkpoint(self, path):
                state, _ = inference_state(load_state(path), "base")
                missing, unexpected = self.model.load_state_dict(state, strict=False)
                bad = [k for k in missing if not (".kv_cache." in k and k.endswith((".k_cache", ".v_cache")))]
                if unexpected or bad:
                    raise RuntimeError(f"StreamVoiceAnon checkpoint mismatch: missing={bad} unexpected={unexpected}")

        wrapper = Wrapper.__new__(Wrapper)
        wrapper.weight_audit = {}  # StrictHelpers records helper loading here
        Wrapper.__init__(wrapper, str(config_path), str(main.resolve()), compile_ar=compile_ar)
        tmp.cleanup()
        assert wrapper.sr == cls.SAMPLE_RATE
        info = {
            "upstream_commit": UPSTREAM["commit"],
            "weights_revision": UPSTREAM["weights_revision"],
            "checkpoint": str(checkpoint) if checkpoint else f"pinned:{MAIN_CHECKPOINT}",
            "content_encoder": str(content_encoder) if content_encoder else f"pinned:{HELPERS['speech_tokenizer'][1]}",
            "compile_ar": compile_ar,
            "protocol": protocol,
            "short_reference": "tiled to one decode window (pad_reference)",
        }
        return cls(wrapper, protocol, info)

    @property
    def latency_ms(self) -> float:
        """Algorithmic latency: one decode chunk plus the decoder delay (excludes compute)."""
        frames = self.protocol["decode_chunk_frames"] + self.protocol["delay"]
        return frames * self.SAMPLES_PER_FRAME / self.SAMPLE_RATE * 1000

    # ---------------------------------------------------------------- target

    def set_target(self, wav: torch.Tensor | np.ndarray) -> None:
        """Target speaker from a mono reference waveform at SAMPLE_RATE."""
        self.target = _mono(wav)

    # ------------------------------------------------------------- inference

    def convert(self, wav: torch.Tensor | np.ndarray, seed_id: str | None = None) -> torch.Tensor:
        """Mono (time,) or (1, time) at SAMPLE_RATE -> converted (time,) at SAMPLE_RATE.

        ``seed_id`` seeds sampling as upstream's evaluation does (SHA-256 of the id).
        """
        if self.target is None:
            raise RuntimeError("Call set_target() first")
        return torch.from_numpy(self._stream(_mono(wav), self.target, seed_id))

    def resynthesize(self, wav: torch.Tensor | np.ndarray, seed_id: str | None = None) -> torch.Tensor:
        """The source re-generated with its own voice as the reference."""
        src = _mono(wav)
        return torch.from_numpy(self._stream(src, src, seed_id))

    def pad_reference(self, ref: np.ndarray) -> np.ndarray:
        """Repeat a short reference until it covers one decode window.

        At stream start upstream fills the vocoder window with the last
        ``decode_window_frames`` reference codes and crashes when the reference
        is shorter (64 frames = 2.97 s). Concatenating copies is what upstream's
        own multi-reference mode ("concat_mel") does. Longer references are
        returned unchanged.
        """
        need = (self.protocol["decode_window_frames"] + 1) * self.SAMPLES_PER_FRAME
        if len(ref) >= need:
            return ref
        return np.tile(ref, -(-need // len(ref)))

    def _stream(self, src: np.ndarray, ref: np.ndarray, seed_id: str | None) -> np.ndarray:
        import soundfile as sf

        if seed_id is not None:
            from streamvoiceanonplus.catalog import utterance_seed

            seed = utterance_seed(seed_id)
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        ref = self.pad_reference(ref)
        # Upstream's stream path reads files; float WAV at the native rate is lossless.
        src_path, ref_path = Path(self._tmp.name) / "src.wav", Path(self._tmp.name) / "ref.wav"
        sf.write(src_path, src, self.SAMPLE_RATE, subtype="FLOAT")
        sf.write(ref_path, ref, self.SAMPLE_RATE, subtype="FLOAT")
        with torch.inference_mode():
            out = self.wrapper.stream_infer(str(src_path), str(ref_path), save_result=False, **self.protocol)
        return np.asarray(out, dtype=np.float32).reshape(-1).copy()


def _mono(wav: torch.Tensor | np.ndarray) -> np.ndarray:
    x = wav.detach().cpu().numpy() if isinstance(wav, torch.Tensor) else np.asarray(wav)
    if x.ndim == 2 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 1:
        raise ValueError(f"Expected mono (time,) or (1, time), got {x.shape}")
    return x.astype(np.float32, copy=True)  # never touch the caller's buffer
