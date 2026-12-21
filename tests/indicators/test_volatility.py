import numpy as np
import pandas as pd
import pytest
from scipy.stats import f, norm

from qkit.indicators.volatility import price_change_oscillator, variance_ratio
from qkit.utils.atr import atr_log


@pytest.fixture
def ohlc():
    rng = np.random.default_rng(0)
    n = 300
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    index = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close}, index=index
    )


# ---------------------------------------------------------------------------
# price_change_oscillator
# ---------------------------------------------------------------------------

def test_pco_mult_too_small_raises(ohlc):
    with pytest.raises(ValueError, match="mult must be"):
        price_change_oscillator(ohlc.high, ohlc.low, ohlc.close, short_length=10, mult=1)


def test_pco_warmup_and_bounds(ohlc):
    short_length, mult = 10, 10
    result = price_change_oscillator(ohlc.high, ohlc.low, ohlc.close, short_length=short_length, mult=mult)

    front_bad = short_length * mult
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()
    assert result.iloc[front_bad:].between(-50, 50).all()


def test_pco_ndarray_input_returns_ndarray(ohlc):
    result = price_change_oscillator(
        ohlc.high.to_numpy(), ohlc.low.to_numpy(), ohlc.close.to_numpy()
    )
    assert isinstance(result, np.ndarray)


def test_pco_reference_small_example(ohlc):
    short_length, mult = 5, 4
    long_length = short_length * mult
    high, low, close = ohlc.high.to_numpy(), ohlc.low.to_numpy(), ohlc.close.to_numpy()
    n = len(close)

    result = price_change_oscillator(high, low, close, short_length=short_length, mult=mult)

    log_close = np.log(close)
    atr = atr_log(high, low, close, long_length).to_numpy()
    c = 0.36 + 1.0 / short_length + 0.7 * np.log(0.5 * mult) / 1.609

    front_bad = long_length
    assert np.isnan(result[:front_bad]).all()

    for icase in range(front_bad, n):
        short_sum = sum(abs(log_close[k] - log_close[k - 1]) for k in range(icase - short_length + 1, icase + 1))
        long_sum = short_sum
        for k in range(icase - long_length + 1, icase - short_length + 1):
            long_sum += abs(log_close[k] - log_close[k - 1])
        short_sum /= short_length
        long_sum /= long_length

        denom = c * atr[icase]
        raw = (short_sum - long_sum) / denom
        expected = 100 * norm.cdf(4 * raw) - 50
        assert result[icase] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# variance_ratio
# ---------------------------------------------------------------------------

def test_variance_ratio_invalid_kind_raises(ohlc):
    with pytest.raises(ValueError, match="kind must be"):
        variance_ratio(ohlc.close, kind="bogus")


def test_variance_ratio_mult_too_small_raises(ohlc):
    with pytest.raises(ValueError, match="mult must be"):
        variance_ratio(ohlc.close, short_length=10, mult=1)


@pytest.mark.parametrize("kind", ["price", "change"])
def test_variance_ratio_warmup_and_bounds(ohlc, kind):
    short_length, mult = 10, 10
    long_length = short_length * mult
    result = variance_ratio(ohlc.close, kind=kind, short_length=short_length, mult=mult)

    front_bad = long_length - 1 if kind == "price" else long_length
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()
    assert result.iloc[front_bad:].between(-50, 50).all()


def test_variance_ratio_ndarray_input_returns_ndarray(ohlc):
    result = variance_ratio(ohlc.close.to_numpy())
    assert isinstance(result, np.ndarray)


@pytest.mark.parametrize("kind", ["price", "change"])
def test_variance_ratio_reference_small_example(ohlc, kind):
    short_length, mult = 5, 4
    long_length = short_length * mult
    close = ohlc.close.to_numpy()
    n = len(close)

    result = variance_ratio(close, kind=kind, short_length=short_length, mult=mult)

    log_close = np.log(close)
    use_change = kind == "change"
    series = np.diff(log_close) if use_change else log_close  # series[i] <-> log_close index i+1 if use_change

    def variance(icase, length):
        if use_change:
            window = series[icase - length : icase]  # log_close indices icase-length+1..icase
        else:
            window = series[icase - length + 1 : icase + 1]
        return np.var(window)  # population variance (ddof=0)

    front_bad = long_length if use_change else long_length - 1
    assert np.isnan(result[:front_bad]).all()

    for icase in range(front_bad, n):
        long_var = variance(icase, long_length)
        short_var = variance(icase, short_length)
        ratio = short_var / long_var if long_var != 0 else 1.0
        if use_change:
            expected = 100 * f.cdf(ratio, 4, 4 * mult) - 50
        else:
            expected = 100 * f.cdf(mult * ratio, 2, 2 * mult) - 50
        assert result[icase] == pytest.approx(expected)


def test_variance_ratio_constant_price_is_neutral_ratio():
    # log(close) constant => short_var == long_var == 0 for kind="price", and
    # diff(log(close)) constant (all zeros) => same for kind="change". Both hit the
    # C++'s `denom > 0.0` guard, producing the "neutral" ratio of 1.0 rather than 0/0.
    close = np.full(30, 100.0)

    price_result = variance_ratio(close, kind="price", short_length=5, mult=4)
    change_result = variance_ratio(close, kind="change", short_length=5, mult=4)

    front_bad_price = 5 * 4 - 1
    front_bad_change = 5 * 4
    expected_price = 100 * f.cdf(4 * 1.0, 2, 2 * 4) - 50
    expected_change = 100 * f.cdf(1.0, 4, 4 * 4) - 50

    np.testing.assert_allclose(price_result[front_bad_price:], expected_price)
    np.testing.assert_allclose(change_result[front_bad_change:], expected_change)


def test_pco_empty_input():
    empty = pd.Series([], dtype=float)
    result = price_change_oscillator(empty, empty, empty)
    assert isinstance(result, pd.Series) and result.empty


def test_price_change_oscillator_short_length_below_one_raises(ohlc):
    with pytest.raises(ValueError, match="short_length must be >= 1"):
        price_change_oscillator(ohlc.high, ohlc.low, ohlc.close, short_length=0)


@pytest.mark.parametrize("kind", ["price", "change"])
def test_variance_ratio_short_length_below_two_raises(ohlc, kind):
    # The variance of one value is 0, which made the output a constant -50.
    with pytest.raises(ValueError, match="short_length must be >= 2"):
        variance_ratio(ohlc.close, short_length=1, kind=kind)
