"""Trials, generation manifests, metric caching and privacy/emotion math (CPU, no pretrained models)."""

import csv
import io
import json

import numpy as np
import pytest
import soundfile as sf

from anonbench.data.packed import PackedCorpus
from anonbench.eval.metrics import Context, Run
from anonbench.eval.metrics.emotion import uar
from anonbench.eval.metrics.privacy import asv_eer, compute_eer, lid_metrics, lid_summary
from anonbench.eval.protocol import load_outputs, run_generation
from anonbench.eval.score import format_table, load_runs
from anonbench.eval.trials import TrialAudio, build_emo, build_vpc, load_trials, read_vpc_lists


def _write_pack(root, speakers, per_speaker, sr, prefix="", extra=None):
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows, offset = [], 0
    with open(root / "audio.bin", "wb") as f:
        for s in range(speakers):
            for u in range(per_speaker):
                n = int(sr * (2.5 + (u % 4)))
                buf = io.BytesIO()
                sf.write(buf, (rng.standard_normal(n) * 0.05).astype(np.float32), sr, format="FLAC")
                data = buf.getvalue()
                f.write(data)
                row = {"id": f"{prefix}{s}-{u}", "speaker": f"{prefix}{s}", "text": f"utterance {u}",
                       "num_samples": n, "offset": offset, "nbytes": len(data)}
                rows.append({**row, **(extra(s, u) if extra else {})})
                offset += len(data)
    (root / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "meta.json").write_text(json.dumps({"sample_rate": sr, "num_utterances": len(rows), "source": "test"}))
    return PackedCorpus(root)


EMOS = ("neutral", "happy", "angry", "sad")


@pytest.fixture(scope="module")
def packs(tmp_path_factory):
    d = tmp_path_factory.mktemp("packs")
    emo_extra = lambda s, u: {"emotion": EMOS[u % 4], "vad": [2.5, 2.5, 2.5], "session": f"Ses0{s % 2 + 1}"}
    return {
        "dev": _write_pack(d / "dev", 3, 6, 16000, prefix="d"),
        "test": _write_pack(d / "test", 4, 6, 16000, prefix="t"),
        "pool": _write_pack(d / "pool", 6, 3, 24000, prefix="p"),
        "emo": _write_pack(d / "emo", 2, 8, 16000, prefix="e", extra=emo_extra),
        "lists": d / "lists",
    }


def _lists(packs):
    root = packs["lists"]
    if not root.exists():
        root.mkdir()
        for split in ("dev", "test"):
            rows = packs[split].rows
            for name, keep in (("enrolls", lambda u: u < 2), ("trials", lambda u: u >= 2)):
                with open(root / f"{split}_{name}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["utterance_id", "speaker_id"])
                    for r in rows:
                        if keep(int(r["id"].split("-")[1])):
                            w.writerow([r["id"], r["speaker"]])
    return read_vpc_lists(root)


def _vpc(packs):
    return build_vpc(packs["dev"], packs["test"], packs["pool"], _lists(packs), pool_speakers=5)


def test_vpc_trials(packs, tmp_path):
    t = _vpc(packs)
    assert t == _vpc(packs)  # deterministic
    count = lambda split, role: sum(it["split"] == split and it["role"] == role for it in t["items"])
    assert (count("dev", "enroll"), count("dev", "trial"), count("test", "enroll"), count("test", "trial")) == (6, 12, 8, 16)
    assert all(it["reference"]["pack"] == "pool" and it["source"]["pack"] == it["split"] for it in t["items"])
    path = tmp_path / "vpc.json"
    path.write_text(json.dumps(t))
    assert load_trials(path)["protocol"] == "vpc"

    bad = _lists(packs)
    bad["test"]["trial"].append("missing-utt")
    with pytest.raises(ValueError, match="not in"):
        build_vpc(packs["dev"], packs["test"], packs["pool"], bad, pool_speakers=5)


def test_emo_trials_and_audio_rates(packs):
    t = build_emo(packs["emo"], packs["pool"], pool_speakers=5)
    assert len(t["items"]) == 16 and {it["emotion"] for it in t["items"]} == set(EMOS)
    only = build_emo(packs["emo"], packs["pool"], pool_speakers=5, sessions=["Ses01"])
    assert 0 < len(only["items"]) < 16
    audio = TrialAudio(t)
    it = t["items"][0]
    ref24 = audio.reference(it)  # pool pack is 24 kHz, source pack 16 kHz: each resampled from its own rate
    ref16 = audio.reference(it, 16000)
    assert abs(len(ref16) - len(ref24) * 16000 / 24000) <= 1
    assert len(audio.source(it, 16000)) == packs["emo"].rows[0]["num_samples"]


class EchoConverter:
    """Returns the source with a fixed gain; records the ids it saw."""

    SAMPLE_RATE = 22050

    def __init__(self):
        self.seen, self.ref_lens = [], []

    def convert_items(self, sources, references, ids):
        self.seen += list(ids)
        self.ref_lens += [len(r) for r in references]
        return [(s * 0.5, None) for s in sources]


def _write_trials(t, tmp_path):
    path = tmp_path / f"{t['protocol']}.json"
    path.write_text(json.dumps(t))
    return path


def test_generation_manifest_and_resume(packs, tmp_path):
    path = _write_trials(_vpc(packs), tmp_path)
    conv = EchoConverter()
    out = tmp_path / "run"
    run_generation(conv, path, out, system="echo", causal=True, latency_ms=10.0, batch_size=3, limit=5)
    meta, rows = load_outputs(out)
    assert meta["system"] == "echo" and meta["sample_rate"] == 22050 and len(rows) == 5
    r = next(iter(rows.values()))
    wav, sr = sf.read(out / r["wav"])
    assert sr == 22050 and abs(len(wav) / sr - r["seconds_in"]) < 1e-3 and r["text"] is None
    # References (24 kHz pack) reach the converter at its own rate.
    pool_secs = {row["id"]: row["num_samples"] / 24000 for row in packs["pool"].rows}
    first = load_trials(path)["items"][0]
    assert abs(conv.ref_lens[0] / 22050 - pool_secs[first["reference"]["utt"]]) < 1e-3

    run_generation(conv, path, out, system="echo", causal=True, latency_ms=10.0, batch_size=3)
    _, rows = load_outputs(out)
    total = len(load_trials(path)["items"])
    # Each call adds one untimed warm-up conversion; no item is written twice.
    assert len(rows) == total and len(conv.seen) == total + 2

    with pytest.raises(SystemExit):
        run_generation(conv, path, out, system="other", causal=True, latency_ms=10.0, batch_size=3)


def test_context_caches_model_outputs(packs, tmp_path):
    t = _vpc(packs)
    path = _write_trials(t, tmp_path)
    run_generation(EchoConverter(), path, tmp_path / "run", system="echo", causal=True, latency_ms=None)
    runs = load_runs(load_trials(path), path.resolve(), [tmp_path / "run"])
    ctx = Context(load_trials(path), path.resolve(), runs, "cpu")
    calls = []

    def fn(w):
        calls.append(1)
        return np.array([len(w), w.std()], np.float32)

    items = ctx.items(split="test")
    src = ctx.cached_arrays(None, "dummy", items, 16000, fn)
    out = ctx.cached_arrays(runs[0], "dummy", items, 16000, fn)
    assert len(calls) == 2 * len(items)
    assert np.allclose([out[i][0] for i in out], [src[i][0] for i in src], atol=2)  # same length after 16k->22.05k->16k
    assert all(out[i][1] < src[i][1] for i in src)  # the echo halves the signal
    again = ctx.cached_arrays(runs[0], "dummy", ctx.items(), 16000, fn)  # only the dev items are new
    assert len(calls) == 2 * len(items) + len(ctx.items(split="dev")) and len(again) == len(ctx.items())
    texts = ctx.cached_texts(None, "asr-dummy", items, 16000, lambda ws: [str(len(w)) for w in ws])
    assert texts == ctx.cached_texts(None, "asr-dummy", items, 16000, lambda ws: pytest.fail("not cached"))


def test_eer():
    assert compute_eer(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0])) == 0.0
    assert compute_eer(np.array([0.1, 0.2, 0.9, 0.8]), np.array([1, 1, 0, 0])) == 1.0
    rng = np.random.default_rng(0)
    assert abs(compute_eer(rng.random(20000), rng.integers(0, 2, 20000)) - 0.5) < 0.02
    assert np.isnan(compute_eer(np.array([0.1]), np.array([1])))
    # Ties are one operating point: equal scores give chance level whatever the order.
    assert compute_eer(np.zeros(4), np.array([1, 0, 1, 0])) == 0.5
    assert compute_eer(np.zeros(4), np.array([0, 0, 1, 1])) == 0.5


def test_asv_eer_with_profiles():
    e = np.eye(3)
    spk = ["a", "a", "b", "b", "c", "c"]
    enroll = [e["abc".index(s)] for s in spk]
    assert asv_eer([e[0], e[1], e[2]], ["a", "b", "c"], enroll, spk) == 0.0  # identity leaks fully
    # Everyone sounds like someone else: targets score below every impostor match.
    assert asv_eer([e[1], e[2], e[0]], ["a", "b", "c"], enroll, spk) > 0.5
    with pytest.raises(ValueError, match="enrollment profile"):
        asv_eer([e[0]], ["z"], enroll, spk)


def _speaker_set(rng, n_spk, per, noise, centers=None):
    centers = rng.standard_normal((n_spk, 32)) if centers is None else centers
    spk = [f"s{i}" for i in range(n_spk) for _ in range(per)]
    embs = [centers[i] + noise * rng.standard_normal(32) for i in range(n_spk) for _ in range(per)]
    return embs, spk, centers


def _lid_splits(noise, seed=0):
    rng = np.random.default_rng(seed)
    splits = {}
    for split in ("dev", "test"):
        e, es, c = _speaker_set(rng, 10, 3, noise)
        t, ts, _ = _speaker_set(rng, 10, 8, noise, c)
        splits[split] = {"enroll": e, "enroll_spk": es, "trial": t, "trial_spk": ts}
    return splits


def test_lid_tracks_linkability():
    clean, _ = lid_metrics(_lid_splits(0.3))
    anon, lids = lid_metrics(_lid_splits(30.0))
    assert len(lids) == 80 and clean["lid_profiles"] == 10
    assert clean["LID_max"] <= np.log2(10) + 1e-9  # cannot disclose more than log2(N) bits
    assert clean["ALID"] > 2.5 and clean["PDR"] > 0.95
    assert abs(anon["ALID"]) < 0.5 and anon["ALID"] < clean["ALID"]
    s = lid_summary(np.array([1.0, -1.0, 2.0, 0.0]))
    assert s == {"ALID": 0.5, "PDR": 0.5, "NDR": 0.5, "LID+": 1.5, "LID-": -0.5, "LID_max": 2.0}


def test_uar():
    gold = ["neutral"] * 8 + ["sad"] * 2
    assert uar(gold, ["neutral"] * 10) == 0.5  # majority guess: chance on two classes, accuracy 0.8
    assert uar(gold, gold) == 1.0
    assert uar(gold, [None] * 10) == 0.0  # unscorable outputs count as wrong


def test_table_shows_present_columns():
    md = format_table({"source": {"WER": 0.1, "UAR": 0.7}, "starvc": {"WER": 0.2, "UAR": 0.5, "latency_ms": None},
                       "sva": {"WER": 0.3, "UAR": 0.6, "latency_ms": 232.2}}).splitlines()
    assert md[0] == "| system | WER | UAR | latency_ms |"
    assert "offline" in md[3] and "232.2" in md[4]
