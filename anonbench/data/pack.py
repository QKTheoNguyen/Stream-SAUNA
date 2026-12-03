"""Pack a corpus into a PackedCorpus (anonbench.data.packed) without extracting it.

    python -m anonbench.data.pack --format libritts    --src raw/train_clean_100.tar.gz --out packs/train_clean_100
    python -m anonbench.data.pack --format librispeech --src raw/LibriSpeech-test-clean.tar.gz --out packs/ls_test_clean
    python -m anonbench.data.pack --format iemocap     --src /path/to/IEMOCAP --out packs/iemocap

Formats:
  libritts     LibriTTS(-R) .tar.gz: <utt>.wav + <utt>.normalized.txt
  librispeech  LibriSpeech .tar.gz: <utt>.flac + <spk>-<chapter>.trans.txt
               (evaluation packs: native 16 kHz, no length filter by default)
  iemocap      IEMOCAP release directory: sentence wavs, the majority emotion
               label of dialog/EmoEvaluation, transcripts of dialog/transcriptions.
               Keeps the usual 4 classes (neutral, happy incl. excited, angry, sad);
               rows get ``emotion``, ``vad`` (valence, activation, dominance), ``session``.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

import numpy as np


def _encode_flac(wav: np.ndarray, sr: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


class PackWriter:
    """Writes audio.bin + index.jsonl, then meta.json last (it marks the pack complete)."""

    def __init__(self, out: str | Path, sample_rate: int, max_seconds: float | None, min_seconds: float):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.sample_rate, self.max_seconds, self.min_seconds = sample_rate, max_seconds, min_seconds
        self.stats: dict[str, Any] = {"kept": 0, "too_long": 0, "too_short": 0, "seconds": 0.0}
        self.offset = 0
        self.blob = open(self.out / "audio.bin.tmp", "wb")
        self.index = open(self.out / "index.jsonl.tmp", "w")

    def add(self, audio: bytes, row: dict[str, Any]) -> bool:
        """Encoded audio (any soundfile format) + row fields (id, speaker, text, ...). False if filtered."""
        import soundfile as sf
        import torch
        import torchaudio.functional as AF

        wav, sr = sf.read(io.BytesIO(audio), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(1)
        if sr != self.sample_rate:
            wav = AF.resample(torch.from_numpy(wav), sr, self.sample_rate).numpy()
        seconds = len(wav) / self.sample_rate
        if self.max_seconds is not None and seconds > self.max_seconds:
            self.stats["too_long"] += 1
            return False
        if seconds < self.min_seconds:
            self.stats["too_short"] += 1
            return False
        data = _encode_flac(wav, self.sample_rate)
        self.blob.write(data)
        self.index.write(json.dumps({**row, "num_samples": len(wav), "offset": self.offset, "nbytes": len(data)}) + "\n")
        self.offset += len(data)
        self.stats["kept"] += 1
        self.stats["seconds"] += seconds
        return True

    def close(self, source: str, **extra: Any) -> dict[str, Any]:
        self.blob.close()
        self.index.close()
        (self.out / "audio.bin.tmp").rename(self.out / "audio.bin")
        (self.out / "index.jsonl.tmp").rename(self.out / "index.jsonl")
        self.stats.update(extra)
        meta = {"sample_rate": self.sample_rate, "num_utterances": self.stats["kept"], "source": source, "stats": self.stats}
        (self.out / "meta.json").write_text(json.dumps(meta, indent=1))
        return self.stats


def _tar_members(tar_path: str | Path) -> Iterator[tuple[str, tarfile.TarFile, tarfile.TarInfo]]:
    with tarfile.open(tar_path, "r|gz") as tar:
        for member in tar:
            if member.isfile():
                yield PurePosixPath(member.name).name, tar, member


def pack_libritts(tar_path: str | Path, out: str | Path, sample_rate: int = 24000, max_seconds: float | None = 20.0, min_seconds: float = 0.5, limit: int | None = None) -> dict:
    w = PackWriter(out, sample_rate, max_seconds, min_seconds)
    pending: dict[str, dict] = {}
    for name, tar, member in _tar_members(tar_path):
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
        speaker, chapter = uid.split("_")[:2]
        w.add(entry["wav"], {"id": uid, "speaker": speaker, "chapter": chapter, "text": entry["text"].decode("utf-8").strip()})
        if limit is not None and w.stats["kept"] >= limit:
            break
    return w.close(str(tar_path), no_text=sum(1 for e in pending.values() if "wav" in e))


def pack_librispeech(tar_path: str | Path, out: str | Path, sample_rate: int = 16000, max_seconds: float | None = None, min_seconds: float = 0.0, limit: int | None = None) -> dict:
    """Transcripts come per chapter, so audio waits until its chapter's .trans.txt is read (and vice versa)."""
    w = PackWriter(out, sample_rate, max_seconds, min_seconds)
    audio: dict[str, bytes] = {}
    texts: dict[str, str] = {}

    def emit(uid: str) -> None:
        speaker, chapter = uid.split("-")[:2]
        w.add(audio.pop(uid), {"id": uid, "speaker": speaker, "chapter": chapter, "text": texts.pop(uid)})

    for name, tar, member in _tar_members(tar_path):
        if name.endswith(".flac"):
            uid = name[: -len(".flac")]
            audio[uid] = tar.extractfile(member).read()
            ready = [uid] if uid in texts else []
        elif name.endswith(".trans.txt"):
            ready = []
            for line in tar.extractfile(member).read().decode("utf-8").splitlines():
                uid, _, text = line.strip().partition(" ")
                if uid:
                    texts[uid] = text
                    if uid in audio:
                        ready.append(uid)
        else:
            continue
        for uid in ready:
            emit(uid)
            if limit is not None and w.stats["kept"] >= limit:
                return w.close(str(tar_path), no_text=len(audio))
    return w.close(str(tar_path), no_text=len(audio), no_audio=len(texts))


IEMOCAP_CLASSES = {"neu": "neutral", "hap": "happy", "exc": "happy", "ang": "angry", "sad": "sad"}
_EMO_LINE = re.compile(r"^\[[\d.]+ - [\d.]+\]\t(\S+)\t(\w+)\t\[([\d., ]+)\]")
_TXT_LINE = re.compile(r"^(Ses\w+) \[[\d.]+-[\d.]+\]: ?(.*)$")


def iemocap_labels(root: str | Path) -> dict[str, dict[str, Any]]:
    """utt -> {emotion (4-class), vad, text, session, speaker} for the utterances with a kept majority label."""
    root = Path(root)
    labels: dict[str, dict[str, Any]] = {}
    texts: dict[str, str] = {}
    for f in sorted(root.glob("Session*/dialog/transcriptions/*.txt")):
        if f.name.startswith("."):
            continue
        for line in f.read_text(errors="replace").splitlines():
            m = _TXT_LINE.match(line.strip())
            if m:
                texts[m.group(1)] = m.group(2).strip()
    for f in sorted(root.glob("Session*/dialog/EmoEvaluation/*.txt")):
        if f.name.startswith("."):
            continue
        for line in f.read_text(errors="replace").splitlines():
            m = _EMO_LINE.match(line)
            if not m or m.group(2) not in IEMOCAP_CLASSES:
                continue
            utt = m.group(1)
            session = "Ses" + utt[3:5]
            labels[utt] = {
                "emotion": IEMOCAP_CLASSES[m.group(2)],
                "vad": [float(x) for x in m.group(3).split(",")],
                "text": texts.get(utt, ""),
                "session": session,
                "speaker": f"{session}_{utt.rsplit('_', 1)[1][0]}",  # the speaking actor's gender
            }
    return labels


def pack_iemocap(root: str | Path, out: str | Path, sample_rate: int = 16000, max_seconds: float | None = None, min_seconds: float = 0.0, limit: int | None = None) -> dict:
    root = Path(root)
    labels = iemocap_labels(root)
    w = PackWriter(out, sample_rate, max_seconds, min_seconds)
    missing = set(labels)
    counts: dict[str, int] = {}
    for wav in sorted(root.glob("Session*/sentences/wav/*/*.wav")):
        utt = wav.stem
        if wav.name.startswith(".") or utt not in labels:
            continue
        missing.discard(utt)
        if w.add(wav.read_bytes(), {"id": utt, **labels[utt]}):
            counts[labels[utt]["emotion"]] = counts.get(labels[utt]["emotion"], 0) + 1
        if limit is not None and w.stats["kept"] >= limit:
            break
    return w.close(str(root), labelled_without_audio=len(missing) if limit is None else None, emotions=counts)


FORMATS = {"libritts": pack_libritts, "librispeech": pack_librispeech, "iemocap": pack_iemocap}
DEFAULT_SR = {"libritts": 24000, "librispeech": 16000, "iemocap": 16000}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--format", choices=sorted(FORMATS), default="libritts")
    p.add_argument("--src", "--tar", dest="src", required=True, help=".tar.gz (libritts, librispeech) or directory (iemocap)")
    p.add_argument("--out", required=True)
    p.add_argument("--sample-rate", type=int, default=None, help="default: 24000 libritts, 16000 otherwise")
    p.add_argument("--max-seconds", type=float, default=None, help="default: 20 for libritts, no limit otherwise")
    p.add_argument("--min-seconds", type=float, default=None, help="default: 0.5 for libritts, 0 otherwise")
    p.add_argument("--limit", type=int, help="stop after this many utterances (debugging)")
    a = p.parse_args()
    train = a.format == "libritts"
    stats = FORMATS[a.format](
        a.src, a.out,
        sample_rate=a.sample_rate or DEFAULT_SR[a.format],
        max_seconds=a.max_seconds if a.max_seconds is not None else (20.0 if train else None),
        min_seconds=a.min_seconds if a.min_seconds is not None else (0.5 if train else 0.0),
        limit=a.limit,
    )
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
