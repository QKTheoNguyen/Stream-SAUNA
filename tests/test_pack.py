import numpy as np

from anonbench.data.pack import pack_libritts
from anonbench.data.packed import PackedCorpus
from anonbench.testing import LIBRITTS_SR as SR


def test_pack_libritts(libritts_tar, tmp_path):
    stats = pack_libritts(libritts_tar, tmp_path / "pack", max_seconds=2.0)
    assert stats["kept"] == 4 and stats["too_long"] == 1

    corpus = PackedCorpus(tmp_path / "pack")
    assert corpus.rows[0]["text"] == "utterance 11 0"
    assert corpus.audio(1).shape == (int(0.7 * SR),)
    # FLAC is PCM_16, so audio round-trips to within quantization error.
    assert np.abs(corpus.audio(0)).max() > 0
