"""Trials, generation manifests and ASV metrics (CPU, no pretrained models)."""

import io
import json

import numpy as np
import pytest
import soundfile as sf

from starvc.data.packed import PackedCorpus
from starvc.eval.protocol import load_outputs, run_generation
from starvc.eval.score import asv_eer, compute_eer, format_table, speaker_models
from starvc.eval.trials import TrialAudio, build_trials, load_trials


def _write_pack(root, speakers, per_speaker, sr=24000, prefix=""):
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
                rows.append({"id": f"{prefix}{s}_{u}", "speaker": f"{prefix}{s}", "text": f"utterance {u}",
                             "num_samples": n, "offset": offset, "nbytes": len(data)})
                offset += len(data)
    (root / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "meta.json").write_text(json.dumps({"sample_rate": sr, "num_utterances": len(rows), "source": "test"}))
    return PackedCorpus(root)


@pytest.fixture(scope="module")
def packs(tmp_path_factory):
    d = tmp_path_factory.mktemp("packs")
    return _write_pack(d / "test", 4, 10), _write_pack(d / "pool", 6, 3, prefix="p")


def _trials(packs, tmp_path):
    test, pool = packs
    t = build_trials(test, pool, num_pairs=8, pool_speakers=5, enroll_per_speaker=2)
    paths = {}
    for name, v in t.items():
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(v))
    return t, paths


def test_trials_are_consistent(packs, tmp_path):
    test, pool = packs
    t, _ = _trials(packs, tmp_path)
    again = build_trials(test, pool, num_pairs=8, pool_speakers=5, enroll_per_speaker=2)
    assert again == t  # deterministic
    vc, pl = t["vc"]["items"], t["pool"]["items"]
    trial = lambda items: [it for it in items if it["role"] == "trial"]
    enroll = lambda items: [it for it in items if it["role"] == "enroll"]
    assert len(trial(vc)) == len(trial(pl)) == 8
    assert [it["source"] for it in trial(vc)] == [it["source"] for it in trial(pl)]
    assert len(enroll(vc)) == len(enroll(pl)) == 4 * 2
    audio = TrialAudio(t["vc"])
    used = {it["source"] for it in trial(vc)} | {it["reference"]["utt"] for it in trial(vc)}
    for it in vc:
        assert it["reference"]["pack"] == "test"
        assert audio.speaker("test", it["reference"]["utt"]) != it["speaker"]
    assert not used & {it["source"] for it in enroll(vc)}
    pool_refs = {it["reference"]["utt"] for it in pl}
    assert all(it["reference"]["pack"] == "pool" for it in pl) and len({u.split("_")[0] for u in pool_refs}) <= 5


class EchoConverter:
    """Returns the source with a fixed gain; records the ids it saw."""

    SAMPLE_RATE = 16000

    def __init__(self):
        self.seen = []

    def convert_items(self, sources, references, ids):
        self.seen += list(ids)
        return [(s * 0.5, None) for s in sources]


def test_generation_manifest_and_resume(packs, tmp_path):
    _, paths = _trials(packs, tmp_path)
    conv = EchoConverter()
    out = tmp_path / "run"
    run_generation(conv, paths["pool"], out, system="echo", causal=True, latency_ms=10.0, batch_size=3, limit=5)
    meta, rows = load_outputs(out)
    assert meta["system"] == "echo" and meta["sample_rate"] == 16000 and len(rows) == 5
    r = next(iter(rows.values()))
    wav, sr = sf.read(out / r["wav"])
    assert sr == 16000 and abs(len(wav) / sr - r["seconds_in"]) < 1e-3 and r["text"] is None

    run_generation(conv, paths["pool"], out, system="echo", causal=True, latency_ms=10.0, batch_size=3)
    _, rows = load_outputs(out)
    total = len(load_trials(paths["pool"])["items"])
    # Each call adds one untimed warm-up conversion; no item is written twice.
    assert len(rows) == total and len(conv.seen) == total + 2

    with pytest.raises(SystemExit):
        run_generation(conv, paths["pool"], out, system="other", causal=True, latency_ms=10.0, batch_size=3)


def test_eer():
    assert compute_eer(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0])) == 0.0
    assert compute_eer(np.array([0.1, 0.2, 0.9, 0.8]), np.array([1, 1, 0, 0])) == 1.0
    rng = np.random.default_rng(0)
    assert abs(compute_eer(rng.random(20000), rng.integers(0, 2, 20000)) - 0.5) < 0.02
    assert np.isnan(compute_eer(np.array([0.1]), np.array([1])))


def test_asv_eer_with_speaker_models():
    e = np.eye(3)
    enroll = [{"id": f"{s}{k}", "speaker": s} for s in "abc" for k in range(2)]
    models = speaker_models({it["id"]: e["abc".index(it["speaker"])] for it in enroll}, enroll)
    assert asv_eer([e[0], e[1], e[2]], ["a", "b", "c"], models) == 0.0  # identity leaks fully
    # Everyone sounds like someone else: targets score below every impostor match.
    assert asv_eer([e[1], e[2], e[0]], ["a", "b", "c"], models) > 0.5
    # Ties are one operating point: equal scores give chance level whatever the order.
    assert compute_eer(np.zeros(4), np.array([1, 0, 1, 0])) == 0.5
    assert compute_eer(np.zeros(4), np.array([0, 0, 1, 1])) == 0.5


def test_table_marks_offline_systems():
    md = format_table({"source": {"WER": 0.1}, "starvc": {"WER": 0.2, "latency_ms": None}, "sva": {"WER": 0.3, "latency_ms": 232.2}})
    assert "offline" in md.splitlines()[3] and "232.2" in md.splitlines()[4]
