"""Pack a LibriTTS(-R) .tar.gz into a PackedCorpus without extracting it.

    python -m starvc.data.pack --tar raw/train_clean_100.tar.gz --out packs/train_clean_100
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np


def _encode_flac(wav: np.ndarray, sr: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def pack_libritts(tar_path: str | Path, out: str | Path, sample_rate: int = 24000, max_seconds: float = 20.0, min_seconds: float = 0.5, limit: int | None = None) -> dict:
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pending: dict[str, dict] = {}
    stats = {"kept": 0, "too_long": 0, "too_short": 0, "no_text": 0, "seconds": 0.0}
    offset = 0
    with tarfile.open(tar_path, "r|gz") as tar, open(out / "audio.bin.tmp", "wb") as blob, open(out / "index.jsonl.tmp", "w") as index:
        for member in tar:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name).name
            if name.endswith(".wav"):
                uid, kind = name[: -len(".wav")], "wav"
            elif name.endswith(".normalized.txt"):
                uid, kind = name[: -len(".normalized.txt")], "text"
            else:
                continue
            entry = pending.setdefault(uid, {})
            entry[kind] = tar.extractfile(member).read()
            if len(entry) < 2:
                continue
            del pending[uid]

            wav, sr = sf.read(io.BytesIO(entry["wav"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(1)
            if sr != sample_rate:
                wav = AF.resample(torch.from_numpy(wav), sr, sample_rate).numpy()
            seconds = len(wav) / sample_rate
            if seconds > max_seconds:
                stats["too_long"] += 1
                continue
            if seconds < min_seconds:
                stats["too_short"] += 1
                continue
            data = _encode_flac(wav, sample_rate)
            blob.write(data)
            speaker, chapter = uid.split("_")[:2]
            row = {
                "id": uid, "speaker": speaker, "chapter": chapter,
                "text": entry["text"].decode("utf-8").strip(),
                "num_samples": len(wav), "offset": offset, "nbytes": len(data),
            }
            index.write(json.dumps(row) + "\n")
            offset += len(data)
            stats["kept"] += 1
            stats["seconds"] += seconds
            if limit is not None and stats["kept"] >= limit:
                break
    stats["no_text"] = sum(1 for e in pending.values() if "wav" in e)
    (out / "audio.bin.tmp").rename(out / "audio.bin")
    (out / "index.jsonl.tmp").rename(out / "index.jsonl")
    meta = {"sample_rate": sample_rate, "num_utterances": stats["kept"], "source": str(tar_path), "stats": stats}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))  # written last: marks the pack complete
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tar", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sample-rate", type=int, default=24000)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--min-seconds", type=float, default=0.5)
    p.add_argument("--limit", type=int, help="stop after this many utterances (debugging)")
    a = p.parse_args()
    stats = pack_libritts(a.tar, a.out, a.sample_rate, a.max_seconds, a.min_seconds, a.limit)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
