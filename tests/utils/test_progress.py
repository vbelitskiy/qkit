import importlib
import sys

import pytest

from qkit.utils import progress


@pytest.fixture
def no_tqdm(monkeypatch):
    """Reload qkit.utils.progress as if tqdm were not installed."""
    monkeypatch.setitem(sys.modules, "tqdm", None)  # makes `import tqdm` raise ImportError
    module = importlib.reload(progress)
    yield module
    monkeypatch.undo()
    importlib.reload(progress)


def test_fallback_iterates_unchanged(no_tqdm):
    assert list(no_tqdm.tqdm(range(5), desc="x", unit="rep")) == [0, 1, 2, 3, 4]


def test_fallback_manual_update_and_close(no_tqdm):
    pbar = no_tqdm.tqdm(total=10, disable=False, desc="x")
    pbar.update(3)
    pbar.close()


def test_fallback_context_manager(no_tqdm):
    with no_tqdm.tqdm(total=2) as pbar:
        pbar.update(1)


def test_algos_run_without_tqdm(no_tqdm):
    import numpy as np

    from qkit.algos.bootstrap import boot_conf_BCa

    x = np.random.default_rng(0).normal(0.001, 0.01, 200)
    lo, hi = boot_conf_BCa(x, n_boot=200, random_state=1, show_progress=True)
    assert lo < hi
