import math

import numpy as np
import pandas as pd
import pytest

from qkit.indicators.specialized import (
    _raw_entropy,
    _raw_mutual_information,
    fti,
    rolling_entropy,
    rolling_mutual_information,
)


@pytest.fixture
def prices():
    rng = np.random.default_rng(42)
    n = 500
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.Series(close, index=pd.date_range("2020-01-01", periods=n, freq="D"))


@pytest.fixture
def alternating():
    """Prices that alternate up/down every bar: a fully predictable direction."""
    return 100.0 + np.tile([0.0, 1.0], 500)


@pytest.fixture
def long_walk():
    rng = np.random.default_rng(42)
    return 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 5000)))


# ---------------------------------------------------------------------------
# raw entropy / mutual information (reference values)
# ---------------------------------------------------------------------------

class TestRawEntropy:
    @pytest.mark.parametrize("word_length", [1, 2, 3, 4])
    def test_alternating_pattern_reference(self, alternating, word_length):
        # Only 2 of the 2^word_length words ever occur, equally often:
        # relative entropy = log(2) / log(2^word_length) = 1 / word_length.
        h = _raw_entropy(alternating[::-1], word_length)
        assert h == pytest.approx(1.0 / word_length, abs=1e-3)

    @pytest.mark.parametrize("word_length", [1, 2, 3, 4])
    def test_random_walk_is_near_one(self, long_walk, word_length):
        h = _raw_entropy(long_walk[::-1], word_length)
        assert 0.995 < h <= 1.0


class TestRawMutualInformation:
    @pytest.mark.parametrize("word_length", [1, 2, 3])
    def test_alternating_pattern_reference(self, alternating, word_length):
        # The current direction is fully determined by the history: MI = log(2).
        mi = _raw_mutual_information(alternating[::-1], word_length)
        assert mi == pytest.approx(math.log(2.0), abs=1e-6)

    @pytest.mark.parametrize("word_length", [1, 2, 3])
    def test_random_walk_is_near_zero(self, long_walk, word_length):
        mi = _raw_mutual_information(long_walk[::-1], word_length)
        assert 0.0 <= mi < 0.005


# ---------------------------------------------------------------------------
# rolling_entropy
# ---------------------------------------------------------------------------

class TestRollingEntropy:
    def test_warmup_length(self, prices):
        result = rolling_entropy(prices, word_length=2, mult=10)
        warmup = 10 * 4  # mult * 2^word_length
        assert result.iloc[:warmup].isna().all()
        assert result.iloc[warmup:].notna().all()

    def test_bounds(self, prices):
        result = rolling_entropy(prices, word_length=2, mult=10)
        valid = result.dropna()
        assert (valid >= -50.0).all() and (valid <= 50.0).all()

    def test_word_length_1(self, prices):
        result = rolling_entropy(prices, word_length=1, mult=10)
        warmup = 10 * 2  # mult * 2^1
        assert result.iloc[:warmup].isna().all()
        assert result.iloc[warmup:].notna().all()

    def test_ndarray_returns_ndarray(self, prices):
        result = rolling_entropy(prices.to_numpy(), word_length=2, mult=5)
        assert isinstance(result, np.ndarray)

    def test_series_preserves_index(self, prices):
        result = rolling_entropy(prices, word_length=2, mult=5)
        assert isinstance(result, pd.Series)
        assert result.index.equals(prices.index)

    def test_word_length_too_small_raises(self, prices):
        with pytest.raises(ValueError, match="word_length must be >= 1"):
            rolling_entropy(prices, word_length=0)

    def test_mult_too_small_raises(self, prices):
        with pytest.raises(ValueError, match="mult must be >= 1"):
            rolling_entropy(prices, mult=0)

    def test_monotonic_series_has_low_entropy(self):
        close = np.arange(1.0, 102.0)
        result = rolling_entropy(close, word_length=2, mult=5)
        valid = result[~np.isnan(result)]
        assert valid.mean() < -20.0

    @pytest.mark.parametrize("word_length", [1, 2, 3, 4])
    def test_random_walk_is_not_saturated(self, prices, word_length):
        valid = rolling_entropy(prices, word_length=word_length, mult=10).dropna()
        assert valid.std() > 5.0
        assert (valid.abs() < 49.99).mean() > 0.9


# ---------------------------------------------------------------------------
# rolling_mutual_information
# ---------------------------------------------------------------------------

class TestRollingMutualInformation:
    def test_warmup_length(self, prices):
        result = rolling_mutual_information(prices, word_length=2, mult=5)
        warmup = 5 * 8  # mult * 2^(word_length+1)
        assert result.iloc[:warmup].isna().all()
        assert result.iloc[warmup:].notna().all()

    def test_bounds(self, prices):
        result = rolling_mutual_information(prices, word_length=2, mult=5)
        valid = result.dropna()
        assert (valid >= -50.0).all() and (valid <= 50.0).all()

    def test_ndarray_returns_ndarray(self, prices):
        result = rolling_mutual_information(prices.to_numpy(), word_length=2, mult=5)
        assert isinstance(result, np.ndarray)

    def test_word_length_too_small_raises(self, prices):
        with pytest.raises(ValueError, match="word_length must be >= 1"):
            rolling_mutual_information(prices, word_length=0)

    def test_predictable_pattern_saturates_high(self, alternating):
        valid = rolling_mutual_information(alternating, word_length=2, mult=5)
        valid = valid[~np.isnan(valid)]
        assert valid.min() > 49.0

    @pytest.mark.parametrize("word_length", [1, 2, 3])
    def test_random_walk_is_not_saturated(self, prices, word_length):
        valid = rolling_mutual_information(prices, word_length=word_length, mult=5).dropna()
        assert valid.std() > 5.0
        assert valid.mean() < 20.0


# ---------------------------------------------------------------------------
# fti
# ---------------------------------------------------------------------------

class TestFTI:
    def test_warmup_length(self, prices):
        result = fti(prices, lookback=50, half_length=15, min_period=5, max_period=30)
        assert result.iloc[:49].isna().all()
        assert result.iloc[49:].notna().all()

    def test_fti_bounds(self, prices):
        result = fti(prices, lookback=50, half_length=15, min_period=5, max_period=30)
        valid = result.dropna()
        assert (valid >= -50.0).all() and (valid <= 50.0).all()

    def test_kind_filtered(self, prices):
        result = fti(prices, lookback=50, half_length=15, min_period=5,
                     max_period=30, kind="filtered")
        valid = result.dropna()
        assert len(valid) > 0
        assert (valid > 0).all()

    def test_kind_width(self, prices):
        result = fti(prices, lookback=50, half_length=15, min_period=5,
                     max_period=30, kind="width")
        valid = result.dropna()
        assert len(valid) > 0
        assert (valid >= 0).all()

    def test_kind_best_period(self, prices):
        result = fti(prices, lookback=50, half_length=15, min_period=5,
                     max_period=30, kind="best_period")
        valid = result.dropna()
        assert len(valid) > 0
        assert (valid >= 5).all() and (valid <= 30).all()

    def test_ndarray_returns_ndarray(self, prices):
        result = fti(prices.to_numpy(), lookback=50, half_length=15,
                     min_period=5, max_period=30)
        assert isinstance(result, np.ndarray)

    def test_invalid_kind_raises(self, prices):
        with pytest.raises(ValueError, match="kind must be one of"):
            fti(prices, lookback=50, half_length=15, min_period=5,
                max_period=30, kind="invalid")

    def test_min_period_too_small_raises(self, prices):
        with pytest.raises(ValueError, match="min_period must be >= 2"):
            fti(prices, lookback=50, half_length=15, min_period=1, max_period=30)

    def test_max_period_lt_min_raises(self, prices):
        with pytest.raises(ValueError, match="max_period must be >= min_period"):
            fti(prices, lookback=50, half_length=15, min_period=10, max_period=5)

    def test_half_length_too_small_raises(self, prices):
        with pytest.raises(ValueError, match="2 \\* half_length must be >= max_period"):
            fti(prices, lookback=50, half_length=10, min_period=5, max_period=30)

    def test_channel_too_short_raises(self, prices):
        with pytest.raises(ValueError, match="lookback - half_length must be >= 2"):
            fti(prices, lookback=16, half_length=15, min_period=5, max_period=30)

    def test_single_period(self, prices):
        result = fti(prices, lookback=50, half_length=15, min_period=10,
                     max_period=10)
        valid = result.dropna()
        assert len(valid) > 0

        bp = fti(prices, lookback=50, half_length=15, min_period=10,
                 max_period=10, kind="best_period")
        assert (bp.dropna() == 10).all()
