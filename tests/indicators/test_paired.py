import numpy as np
import pandas as pd
import pytest

from qkit.indicators.paired import (
    cmma_diff,
    correlation,
    delta_correlation,
    deviation_from_predicted,
    purify,
    trend_diff,
)


@pytest.fixture
def paired_ohlc():
    rng = np.random.default_rng(42)
    n = 400
    # Market 1
    c1 = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o1 = c1 * (1 + rng.normal(0, 0.002, n))
    h1 = np.maximum(o1, c1) * (1 + np.abs(rng.normal(0, 0.003, n)))
    l1 = np.minimum(o1, c1) * (1 - np.abs(rng.normal(0, 0.003, n)))
    # Market 2 (correlated with market 1)
    c2 = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, n) + 0.005 * np.log(c1 / 100)))
    o2 = c2 * (1 + rng.normal(0, 0.002, n))
    h2 = np.maximum(o2, c2) * (1 + np.abs(rng.normal(0, 0.003, n)))
    l2 = np.minimum(o2, c2) * (1 - np.abs(rng.normal(0, 0.003, n)))
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "close1": c1, "high1": h1, "low1": l1, "open1": o1,
        "close2": c2, "high2": h2, "low2": l2, "open2": o2,
    }, index=idx)


# ---------------------------------------------------------------------------
# correlation
# ---------------------------------------------------------------------------

class TestCorrelation:
    def test_warmup_length(self, paired_ohlc):
        result = correlation(paired_ohlc.close1, paired_ohlc.close2, lookback=20)
        assert result.iloc[:19].isna().all()
        assert result.iloc[19:].notna().all()

    def test_bounds(self, paired_ohlc):
        result = correlation(paired_ohlc.close1, paired_ohlc.close2, lookback=20)
        valid = result.dropna()
        assert (valid >= -50.0).all() and (valid <= 50.0).all()

    def test_perfectly_correlated(self):
        x = np.arange(1.0, 51.0)
        y = 2.0 * x + 10.0
        result = correlation(x, y, lookback=20)
        assert not np.isnan(result[-1])
        assert result[-1] == pytest.approx(50.0, abs=0.01)

    def test_ndarray_returns_ndarray(self, paired_ohlc):
        result = correlation(paired_ohlc.close1.to_numpy(), paired_ohlc.close2.to_numpy())
        assert isinstance(result, np.ndarray)

    def test_series_preserves_index(self, paired_ohlc):
        result = correlation(paired_ohlc.close1, paired_ohlc.close2)
        assert isinstance(result, pd.Series)
        assert result.index.equals(paired_ohlc.index)


# ---------------------------------------------------------------------------
# delta_correlation
# ---------------------------------------------------------------------------

class TestDeltaCorrelation:
    def test_warmup_length(self, paired_ohlc):
        result = delta_correlation(paired_ohlc.close1, paired_ohlc.close2,
                                   lookback=20, lag=10)
        warmup = 20 - 1 + 10
        assert result.iloc[:warmup].isna().all()
        assert result.iloc[warmup:].notna().all()

    def test_lag_too_small_raises(self, paired_ohlc):
        with pytest.raises(ValueError, match="lag must be >= 1"):
            delta_correlation(paired_ohlc.close1, paired_ohlc.close2, lag=0)

    def test_constant_correlation_gives_zero_delta(self):
        x = np.arange(1.0, 101.0)
        y = 3.0 * x
        result = delta_correlation(x, y, lookback=20, lag=5)
        valid = result[~np.isnan(result)]
        assert np.allclose(valid, 0.0, atol=0.01)


# ---------------------------------------------------------------------------
# deviation_from_predicted
# ---------------------------------------------------------------------------

class TestDeviationFromPredicted:
    def test_warmup_length(self, paired_ohlc):
        result = deviation_from_predicted(paired_ohlc.close1, paired_ohlc.close2,
                                          lookback=20)
        assert result.iloc[:19].isna().all()
        assert result.iloc[19:].notna().all()

    def test_bounds(self, paired_ohlc):
        result = deviation_from_predicted(paired_ohlc.close1, paired_ohlc.close2,
                                          lookback=20)
        valid = result.dropna()
        assert (valid >= -50.0).all() and (valid <= 50.0).all()

    def test_identical_series_near_zero(self):
        x = np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 100)))
        result = deviation_from_predicted(x, x, lookback=20)
        valid = result[~np.isnan(result)]
        assert np.allclose(valid, 0.0, atol=0.01)

    def test_smoothing_reduces_variance(self, paired_ohlc):
        raw = deviation_from_predicted(paired_ohlc.close1, paired_ohlc.close2,
                                       lookback=20, smooth_length=0)
        smoothed = deviation_from_predicted(paired_ohlc.close1, paired_ohlc.close2,
                                            lookback=20, smooth_length=5)
        assert smoothed.dropna().std() < raw.dropna().std()

    def test_ndarray_returns_ndarray(self, paired_ohlc):
        result = deviation_from_predicted(paired_ohlc.close1.to_numpy(),
                                          paired_ohlc.close2.to_numpy())
        assert isinstance(result, np.ndarray)

    def test_series_shorter_than_lookback_with_smoothing(self, paired_ohlc):
        short1, short2 = paired_ohlc.close1.iloc[:10], paired_ohlc.close2.iloc[:10]
        result = deviation_from_predicted(short1, short2, lookback=20, smooth_length=5)
        assert len(result) == 10
        assert result.isna().all()


# ---------------------------------------------------------------------------
# purify
# ---------------------------------------------------------------------------

class TestPurify:
    @pytest.mark.parametrize("kwargs", [
        dict(trend_length=1),
        dict(accel_length=2),
        dict(vol_length=1),
        dict(trend_length=-5),
    ])
    def test_undefined_inner_window_raises(self, paired_ohlc, kwargs):
        with pytest.raises(ValueError, match="must be 0 \\(disabled\\) or >="):
            purify(paired_ohlc.close1, paired_ohlc.close2, lookback=50, **kwargs)

    def test_warmup_length(self, paired_ohlc):
        result = purify(paired_ohlc.close1, paired_ohlc.close2,
                        lookback=50, trend_length=10, accel_length=10,
                        vol_length=15)
        warmup = 50 + 15 - 1  # lookback + max_inner - 1
        assert result.iloc[:warmup].isna().all()
        assert result.iloc[warmup:].notna().all()

    def test_bounds(self, paired_ohlc):
        result = purify(paired_ohlc.close1, paired_ohlc.close2,
                        lookback=50, trend_length=10, accel_length=0,
                        vol_length=15)
        valid = result.dropna()
        assert (valid >= -50.0).all() and (valid <= 50.0).all()

    def test_no_predictors_raises(self, paired_ohlc):
        with pytest.raises(ValueError, match="at least one predictor"):
            purify(paired_ohlc.close1, paired_ohlc.close2,
                   trend_length=0, accel_length=0, vol_length=0)

    def test_trend_only(self, paired_ohlc):
        result = purify(paired_ohlc.close1, paired_ohlc.close2,
                        lookback=50, trend_length=10, accel_length=0,
                        vol_length=0)
        valid = result.dropna()
        assert len(valid) > 0
        assert valid.notna().all()

    def test_use_log_false(self, paired_ohlc):
        result = purify(paired_ohlc.close1, paired_ohlc.close2,
                        lookback=50, trend_length=10, accel_length=0,
                        vol_length=0, use_log=False)
        valid = result.dropna()
        assert len(valid) > 0

    def test_ndarray_returns_ndarray(self, paired_ohlc):
        result = purify(paired_ohlc.close1.to_numpy(), paired_ohlc.close2.to_numpy(),
                        lookback=50, trend_length=10, accel_length=0, vol_length=0)
        assert isinstance(result, np.ndarray)


# ---------------------------------------------------------------------------
# trend_diff
# ---------------------------------------------------------------------------

class TestTrendDiff:
    def test_warmup_length(self, paired_ohlc):
        d = paired_ohlc
        result = trend_diff(d.close1, d.high1, d.low1,
                            d.close2, d.high2, d.low2,
                            lookback=20, atr_length=50)
        warmup = max(20 - 1, 50)
        assert result.iloc[:warmup].isna().all()
        assert result.iloc[warmup:].notna().all()

    def test_identical_markets_near_zero(self):
        rng = np.random.default_rng(7)
        n = 200
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        h = c * (1 + np.abs(rng.normal(0, 0.003, n)))
        l = c * (1 - np.abs(rng.normal(0, 0.003, n)))
        result = trend_diff(c, h, l, c, h, l, lookback=20, atr_length=50)
        valid = result[~np.isnan(result)]
        assert np.allclose(valid, 0.0, atol=1e-10)

    def test_ndarray_returns_ndarray(self, paired_ohlc):
        d = paired_ohlc
        result = trend_diff(d.close1.to_numpy(), d.high1.to_numpy(), d.low1.to_numpy(),
                            d.close2.to_numpy(), d.high2.to_numpy(), d.low2.to_numpy())
        assert isinstance(result, np.ndarray)


# ---------------------------------------------------------------------------
# cmma_diff
# ---------------------------------------------------------------------------

class TestCmmaDiff:
    def test_warmup_length(self, paired_ohlc):
        d = paired_ohlc
        result = cmma_diff(d.high1, d.low1, d.close1,
                           d.high2, d.low2, d.close2,
                           price_lookback=20, atr_lookback=50)
        warmup = max(20, 50)
        assert result.iloc[:warmup].isna().all()
        assert result.iloc[warmup:].notna().all()

    def test_identical_markets_near_zero(self):
        rng = np.random.default_rng(7)
        n = 200
        c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))))
        h = pd.Series(c * (1 + np.abs(rng.normal(0, 0.003, n))))
        l = pd.Series(c * (1 - np.abs(rng.normal(0, 0.003, n))))
        result = cmma_diff(h, l, c, h, l, c, price_lookback=20, atr_lookback=50)
        valid = result.dropna()
        assert np.allclose(valid, 0.0, atol=1e-10)

    def test_ndarray_returns_ndarray(self, paired_ohlc):
        d = paired_ohlc
        result = cmma_diff(d.high1.to_numpy(), d.low1.to_numpy(), d.close1.to_numpy(),
                           d.high2.to_numpy(), d.low2.to_numpy(), d.close2.to_numpy())
        assert isinstance(result, np.ndarray)


def test_correlation_lookback_below_three_raises(paired_ohlc):
    # A rank correlation of 2 points is always +1 or -1.
    df = paired_ohlc
    with pytest.raises(ValueError, match="lookback must be >= 3"):
        correlation(df.close1, df.close2, lookback=2)
    with pytest.raises(ValueError, match="lookback must be >= 3"):
        delta_correlation(df.close1, df.close2, lookback=2)


def test_deviation_from_predicted_lookback_below_three_raises(paired_ohlc):
    # A line through 2 points fits exactly; the output was rounding residue.
    df = paired_ohlc
    with pytest.raises(ValueError, match="lookback must be >= 3"):
        deviation_from_predicted(df.close1, df.close2, lookback=2)


@pytest.mark.parametrize(
    "lengths, n_pred",
    [
        ({}, 3),
        ({"accel_length": 0, "vol_length": 0}, 1),
    ],
)
def test_purify_lookback_needs_predictors_plus_two(paired_ohlc, lengths, n_pred):
    # With no more training cases than regression columns the fit is exact.
    df = paired_ohlc
    with pytest.raises(ValueError, match=f"predictors \\+ 2 = {n_pred + 2}"):
        purify(df.close1, df.close2, lookback=n_pred + 1, **lengths)
    values = purify(df.close1, df.close2, lookback=n_pred + 2, **lengths).dropna()
    assert values.abs().max() > 1.0
