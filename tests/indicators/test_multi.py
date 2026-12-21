import numpy as np
import pandas as pd
import pytest

from qkit.indicators.multi import (
    absorption_ratio,
    absorption_shift,
    clump,
    coherence,
    cross_iqr,
    cross_median,
    cross_range,
    mahalanobis,
    cross_rank,
)


@pytest.fixture
def universe():
    rng = np.random.default_rng(42)
    n = 400
    n_markets = 10
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    close = {}
    high = {}
    low = {}
    for i in range(n_markets):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        h = c * (1 + np.abs(rng.normal(0, 0.003, n)))
        l = c * (1 - np.abs(rng.normal(0, 0.003, n)))
        close[f"mkt_{i}"] = c
        high[f"mkt_{i}"] = h
        low[f"mkt_{i}"] = l
    return (
        pd.DataFrame(close, index=idx),
        pd.DataFrame(high, index=idx),
        pd.DataFrame(low, index=idx),
    )


# ---------------------------------------------------------------------------
# rank
# ---------------------------------------------------------------------------

class TestCrossRank:
    def test_output_shape(self, universe):
        close, high, low = universe
        result = cross_rank(close, high, low, basis="trend", market=0,
                      lookback=20, atr_length=50)
        assert isinstance(result, pd.Series)
        assert len(result) == len(close)

    def test_bounds(self, universe):
        close, high, low = universe
        result = cross_rank(close, high, low, basis="trend", market=0,
                      lookback=20, atr_length=50)
        valid = result.dropna()
        assert (valid >= -50.0).all() and (valid <= 50.0).all()

    def test_market_by_name(self, universe):
        close, high, low = universe
        result = cross_rank(close, high, low, market="mkt_3", lookback=20, atr_length=50)
        assert result.dropna().shape[0] > 0

    def test_cmma_basis(self, universe):
        close, high, low = universe
        result = cross_rank(close, high, low, basis="cmma", market=0,
                      lookback=20, atr_length=50)
        assert result.dropna().shape[0] > 0

    def test_invalid_basis_raises(self, universe):
        close, high, low = universe
        with pytest.raises(ValueError, match="basis must be"):
            cross_rank(close, high, low, basis="invalid")


# ---------------------------------------------------------------------------
# cross_median / cross_range / cross_iqr / clump
# ---------------------------------------------------------------------------

class TestCrossStat:
    def test_median_output(self, universe):
        close, high, low = universe
        result = cross_median(close, high, low, lookback=20, atr_length=50)
        assert isinstance(result, pd.Series)
        valid = result.dropna()
        assert len(valid) > 0

    def test_range_nonnegative(self, universe):
        close, high, low = universe
        result = cross_range(close, high, low, lookback=20, atr_length=50)
        valid = result.dropna()
        assert (valid >= 0).all()

    def test_iqr_le_range(self, universe):
        close, high, low = universe
        r = cross_range(close, high, low, lookback=20, atr_length=50)
        iq = cross_iqr(close, high, low, lookback=20, atr_length=50)
        valid = r.dropna().index.intersection(iq.dropna().index)
        assert (iq[valid] <= r[valid] + 1e-10).all()

    def test_clump_mostly_zero(self, universe):
        close, high, low = universe
        result = clump(close, high, low, lookback=20, atr_length=50)
        zero_frac = (result == 0).mean()
        assert zero_frac > 0.3

    def test_identical_markets_zero_range(self):
        rng = np.random.default_rng(7)
        n = 200
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        h = c * 1.01
        l = c * 0.99
        idx = pd.date_range("2020-01-01", periods=n, freq="D")
        close = pd.DataFrame({"a": c, "b": c, "c": c}, index=idx)
        high = pd.DataFrame({"a": h, "b": h, "c": h}, index=idx)
        low = pd.DataFrame({"a": l, "b": l, "c": l}, index=idx)
        result = cross_range(close, high, low, lookback=20, atr_length=50)
        valid = result.dropna()
        assert np.allclose(valid, 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# mahalanobis
# ---------------------------------------------------------------------------

class TestMahalanobis:
    def test_warmup_length(self, universe):
        close, _, _ = universe
        result = mahalanobis(close, lookback=50)
        assert result.iloc[:51].isna().all()
        assert result.iloc[51:].notna().all()

    def test_nonnegative(self, universe):
        close, _, _ = universe
        result = mahalanobis(close, lookback=50)
        valid = result.dropna()
        assert (valid >= 0).all()

    def test_smoothing(self, universe):
        close, _, _ = universe
        raw = mahalanobis(close, lookback=50, smooth_length=0)
        smoothed = mahalanobis(close, lookback=50, smooth_length=10)
        assert smoothed.dropna().std() < raw.dropna().std()

    def test_output_shape(self, universe):
        close, _, _ = universe
        result = mahalanobis(close, lookback=50)
        assert isinstance(result, pd.Series)
        assert len(result) == len(close)
        assert result.index.equals(close.index)


# ---------------------------------------------------------------------------
# absorption_ratio
# ---------------------------------------------------------------------------

class TestAbsorptionRatio:
    def test_warmup_length(self, universe):
        close, _, _ = universe
        result = absorption_ratio(close, lookback=50, fraction=0.2)
        assert result.iloc[:49].isna().all()
        assert result.iloc[49:].notna().all()

    def test_bounds(self, universe):
        close, _, _ = universe
        result = absorption_ratio(close, lookback=50, fraction=0.2)
        valid = result.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_output_shape(self, universe):
        close, _, _ = universe
        result = absorption_ratio(close, lookback=50)
        assert isinstance(result, pd.Series)
        assert result.index.equals(close.index)


# ---------------------------------------------------------------------------
# absorption_shift
# ---------------------------------------------------------------------------

class TestAbsorptionShift:
    def test_warmup_length(self, universe):
        close, _, _ = universe
        result = absorption_shift(close, lookback=50, long_lookback=50,
                                  short_lookback=10)
        warmup = 50 - 1 + 50 - 1
        assert result.iloc[:warmup].isna().all()
        assert result.iloc[warmup:].notna().all()

    def test_output_shape(self, universe):
        close, _, _ = universe
        result = absorption_shift(close, lookback=50, long_lookback=50,
                                  short_lookback=10)
        assert isinstance(result, pd.Series)
        assert result.index.equals(close.index)


# ---------------------------------------------------------------------------
# coherence
# ---------------------------------------------------------------------------

class TestCoherence:
    def test_warmup_length(self, universe):
        close, _, _ = universe
        result = coherence(close, lookback=50)
        assert result.iloc[:49].isna().all()
        assert result.iloc[49:].notna().all()

    def test_output_shape(self, universe):
        close, _, _ = universe
        result = coherence(close, lookback=50)
        assert isinstance(result, pd.Series)
        assert result.index.equals(close.index)

    def test_delta_coherence(self, universe):
        close, _, _ = universe
        result = coherence(close, lookback=50, lag=5)
        warmup = 49 + 5
        assert result.iloc[:warmup].isna().all()
        assert result.iloc[warmup:].notna().all()

    def test_perfectly_correlated_markets_high_coherence(self):
        rng = np.random.default_rng(7)
        n = 200
        base = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        idx = pd.date_range("2020-01-01", periods=n, freq="D")
        close = pd.DataFrame({
            "a": base,
            "b": base * 1.1 + rng.normal(0, 0.01, n),
            "c": base * 0.9 + rng.normal(0, 0.01, n),
        }, index=idx)
        result = coherence(close, lookback=50)
        valid = result.dropna()
        assert valid.mean() > 30


# ---------------------------------------------------------------------------
# warm-up and parameter validation
# ---------------------------------------------------------------------------

def test_clump_warmup_is_nan(universe):
    close, high, low = universe
    result = clump(close, high, low, lookback=20, atr_length=50)
    basis_warmup = cross_median(close, high, low, lookback=20, atr_length=50).isna()
    assert basis_warmup.any()
    pd.testing.assert_series_equal(result.isna(), basis_warmup, check_names=False)


def test_single_market_raises(universe):
    close, high, low = universe
    one = ["mkt_0"]
    with pytest.raises(ValueError, match="at least 2 markets"):
        cross_rank(close[one], high[one], low[one], lookback=20, atr_length=50)
    with pytest.raises(ValueError, match="at least 2 markets"):
        coherence(close[one], lookback=50)


@pytest.mark.parametrize("short, long", [(50, 50), (60, 50), (0, 50)])
def test_absorption_shift_invalid_lookbacks_raise(universe, short, long):
    close, _, _ = universe
    with pytest.raises(ValueError, match="short_lookback < long_lookback"):
        absorption_shift(close, lookback=50, long_lookback=long, short_lookback=short)


def _assert_varies(series):
    values = series.dropna()
    assert len(values) > 0 and values.nunique() > 1


def test_mahalanobis_lookback_needs_markets_plus_two(universe):
    # 10 markets: below lookback 12 the F statistic has no degrees of freedom
    # and the output was 0 on every bar.
    close, _, _ = universe
    with pytest.raises(ValueError, match="markets \\+ 2 = 12"):
        mahalanobis(close, lookback=11)
    _assert_varies(mahalanobis(close, lookback=12))


def test_absorption_ratio_lookback_needs_more_eigenvalues_than_kept(universe):
    # 10 markets, fraction 0.2: k = 2 retained eigenvalues, so lookback >= 5.
    close, _, _ = universe
    with pytest.raises(ValueError, match="k \\+ 3 = 5"):
        absorption_ratio(close, lookback=4, fraction=0.2)
    with pytest.raises(ValueError, match="k \\+ 3 = 5"):
        absorption_shift(close, lookback=4, long_lookback=50, short_lookback=10)
    _assert_varies(absorption_ratio(close, lookback=5, fraction=0.2))


def test_coherence_lookback_below_four_raises(universe):
    close, _, _ = universe
    with pytest.raises(ValueError, match="lookback must be >= 4"):
        coherence(close, lookback=3)
    _assert_varies(coherence(close, lookback=4))
