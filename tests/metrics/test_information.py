import numpy as np
import pandas as pd
import pytest

from qkit.metrics.information import entropy, iqr_ratio


# ---------------------------------------------------------------------------
# entropy
# ---------------------------------------------------------------------------

def test_entropy_uniform_is_one():
    x = np.linspace(0, 1, 10_000)
    assert entropy(x) == pytest.approx(1.0, abs=0.05)


def test_entropy_constant_is_nan():
    assert np.isnan(entropy(np.array([5.0])))


def test_entropy_two_elements():
    result = entropy(np.array([0.0, 1.0]))
    assert 0.0 <= result <= 1.0


def test_entropy_explicit_bins():
    rng = np.random.default_rng(42)
    x = rng.uniform(0, 1, 5000)
    e10 = entropy(x, n_bins=10)
    e5 = entropy(x, n_bins=5)
    assert 0.9 < e10 <= 1.0
    assert 0.9 < e5 <= 1.0


def test_entropy_heavy_tails_lower():
    rng = np.random.default_rng(42)
    uniform = rng.uniform(0, 1, 5000)
    heavy = np.concatenate([rng.normal(0, 1, 5000), [100.0, -100.0]])
    assert entropy(uniform) > entropy(heavy)


def test_entropy_ignores_nans():
    x = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0])
    result = entropy(x, n_bins=3)
    assert np.isfinite(result)


def test_entropy_accepts_series():
    s = pd.Series(np.linspace(0, 1, 1000))
    assert 0.9 < entropy(s) <= 1.0


def test_entropy_empty_is_nan():
    assert np.isnan(entropy(np.array([])))


# ---------------------------------------------------------------------------
# iqr_ratio
# ---------------------------------------------------------------------------

def test_iqr_ratio_uniform():
    x = np.linspace(0, 1, 10_000)
    assert iqr_ratio(x) == pytest.approx(2.0, abs=0.01)


def test_iqr_ratio_with_outliers():
    rng = np.random.default_rng(42)
    clean = rng.uniform(0, 1, 5000)
    dirty = np.concatenate([clean, [100.0, -100.0]])
    assert iqr_ratio(dirty) > iqr_ratio(clean)


def test_iqr_ratio_custom_quantiles():
    x = np.linspace(0, 1, 10_000)
    r = iqr_ratio(x, q=(0.10, 0.90))
    assert r == pytest.approx(1 / 0.8, abs=0.01)


def test_iqr_ratio_constant_is_nan():
    assert np.isnan(iqr_ratio(np.ones(100)))


def test_iqr_ratio_spike_on_flat_series_is_inf():
    x = np.ones(100)
    x[50] = 5.0
    assert iqr_ratio(x) == np.inf


def test_iqr_ratio_ignores_nans():
    x = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0])
    assert np.isfinite(iqr_ratio(x))


def test_iqr_ratio_accepts_series():
    s = pd.Series(np.linspace(0, 1, 1000))
    assert np.isfinite(iqr_ratio(s))


def test_iqr_ratio_empty_is_nan():
    assert np.isnan(iqr_ratio(np.array([])))


def test_iqr_ratio_single_element_is_nan():
    assert np.isnan(iqr_ratio(np.array([42.0])))


@pytest.mark.parametrize("n_bins", [0, 1])
def test_entropy_fewer_than_two_bins_raises(n_bins):
    with pytest.raises(ValueError, match="n_bins must be >= 2"):
        entropy(np.random.default_rng(0).normal(size=100), n_bins=n_bins)
