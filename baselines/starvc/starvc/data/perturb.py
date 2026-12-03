"""Source perturbation for training: random pitch and formant shift (NANSY-style).

Removes the speaker's pitch and timbre from the source before the semantic
encoder, so the target voice has to come from the speaker reference. Uses
Praat's "Change gender" (via praat-parselmouth, in the ``train`` extra), which
keeps the duration. Ranges follow NANSY (Choi et al. 2021): formant ratio
U(1, 1.4), pitch-median ratio U(1, 2), pitch-range ratio U(1, 1.5), each
inverted with probability 0.5.

Praat can fail on rare clips: it raises on clips with almost no voicing, and
it can loop forever in PSOLA for some settings (seen once in 60k calls:
LibriTTS-R 576_129623_000057_000001, formant 0.736, median 312 -> 277 Hz,
range 1.42). A hung C++ call cannot be interrupted from Python, so each call
runs in a forked child with a time limit. On failure the shift is retried with
formants only, then the clip is returned unchanged.
"""

from __future__ import annotations

import math
import os
import random
import select
import signal

import numpy as np

PITCH_FLOOR, PITCH_CEIL = 75.0, 600.0
TIMEOUT_S = 10.0  # normal calls take < 0.3 s on a 20 s clip


def _ratio(rng: random.Random, hi: float) -> float:
    r = rng.uniform(1.0, hi)
    return r if rng.random() < 0.5 else 1.0 / r


def _change_gender(wav: np.ndarray, sample_rate: int, formant: float, median: float, pitch_range: float) -> np.ndarray:
    import parselmouth
    from parselmouth.praat import call

    sound = parselmouth.Sound(wav.astype(np.float64), sample_rate)
    out = call(sound, "Change gender", PITCH_FLOOR, PITCH_CEIL, formant, median, pitch_range, 1.0)
    return out.values[0].astype(np.float32)


def _in_child(fn, timeout: float, *args) -> np.ndarray | None:
    """``fn(*args)`` (returning float32 1-D) in a forked child; None on error or timeout."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child: compute, send raw float32 bytes, exit without cleanup
        os.close(r)
        try:
            data = np.ascontiguousarray(fn(*args), dtype=np.float32).tobytes()
            view = memoryview(data)
            while view:
                view = view[os.write(w, view):]
            code = 0
        except BaseException:
            code = 1
        os._exit(code)
    os.close(w)
    chunks, ok = [], False
    try:
        deadline = _now() + timeout
        while True:
            left = deadline - _now()
            if left <= 0 or not select.select([r], [], [], left)[0]:
                break  # timeout
            chunk = os.read(r, 1 << 20)
            if not chunk:
                ok = True
                break
            chunks.append(chunk)
    finally:
        os.close(r)
        if not ok:
            os.kill(pid, signal.SIGKILL)
        _, status = os.waitpid(pid, 0)
    if not ok or not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
        return None
    return np.frombuffer(b"".join(chunks), dtype=np.float32)


def _now() -> float:
    import time

    return time.monotonic()


def perturb(wav: np.ndarray, sample_rate: int, rng: random.Random, timeout: float = TIMEOUT_S) -> np.ndarray:
    """Randomly pitch- and formant-shifted copy of ``wav`` (same length, float32)."""
    import parselmouth
    from parselmouth.praat import call

    formant, pitch, pitch_range = _ratio(rng, 1.4), _ratio(rng, 2.0), _ratio(rng, 1.5)
    try:
        sound = parselmouth.Sound(wav.astype(np.float64), sample_rate)
        median = call(call(sound, "To Pitch", 0.0, PITCH_FLOOR, PITCH_CEIL), "Get quantile", 0, 0, 0.5, "Hertz")
    except parselmouth.PraatError:
        median = math.nan
    # Unvoiced input has no median: shift formants only (0 = keep pitch).
    new_median = 0.0 if math.isnan(median) else median * pitch
    y = None
    for m, r in ((new_median, pitch_range), (0.0, 1.0)):
        y = _in_child(_change_gender, timeout, wav, sample_rate, formant, m, r)
        if y is not None:
            break
    if y is None:
        return wav.astype(np.float32)
    y = y[: len(wav)]
    if len(y) < len(wav):
        y = np.pad(y, (0, len(wav) - len(y)))
    peak = float(np.abs(y).max(initial=0.0))
    return y / peak if peak > 1.0 else y
