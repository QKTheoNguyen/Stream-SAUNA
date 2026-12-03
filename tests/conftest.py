import pytest

from anonbench.testing import make_libritts_tar


@pytest.fixture
def libritts_tar(tmp_path):
    return make_libritts_tar(tmp_path / "train_clean_toy.tar.gz")
