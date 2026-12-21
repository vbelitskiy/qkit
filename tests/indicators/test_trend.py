import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from qkit.indicators.trend import (
    adx,
    aroon,
    detrended_rsi,
    linear_per_atr,
    ma_diff,
    macd,
    ppo,
    price_intensity,
    rsi,
    stochastic,
    stochastic_rsi,
    trend,
)
from qkit.utils.atr import atr_log
from qkit.utils.legendre import legendre_3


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
# rsi
# ---------------------------------------------------------------------------

def test_rsi_warmup_and_bounds(ohlc):
    result = rsi(ohlc.close, period=14)
    assert result.iloc[:14].isna().all()
    assert result.iloc[14:].notna().all()
    assert result.iloc[14:].between(0, 100).all()


def test_rsi_period_too_short_raises(ohlc):
    with pytest.raises(ValueError, match="period must be >= 2"):
        rsi(ohlc.close, period=1)


def test_rsi_series_too_short_is_all_nan():
    close = pd.Series([100.0, 101.0])
    result = rsi(close, period=2)
    assert result.isna().all()


def test_rsi_ndarray_input_returns_ndarray(ohlc):
    result = rsi(ohlc.close.to_numpy(), period=14)
    assert isinstance(result, np.ndarray)


def test_rsi_reference_values():
    close = pd.Series([100.0, 102.0, 101.0, 105.0, 103.0, 107.0, 106.0, 110.0])
    result = rsi(close, period=2)

    expected = [
        np.nan, np.nan,
        100 / 1.5,
        100 * 2.5 / 2.75,
        100 * 1.25 / 2.375,
        100 * 2.625 / 3.1875,
        100 * 1.3125 / 2.09375,
        100 * 2.65625 / 3.046875,
    ]
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-6)


def test_rsi_leading_nan_computed_on_valid_bars(ohlc):
    """A symbol listed mid-history (leading NaN) must still get RSI values."""
    close = ohlc.close.copy()
    close.iloc[:50] = np.nan
    period = 14

    result = rsi(close, period=period)

    assert result.iloc[:50].isna().all()
    assert result.iloc[50 : 50 + period].isna().all()  # warm-up counts valid bars only
    assert result.iloc[50 + period :].notna().all()
    np.testing.assert_allclose(
        result.dropna().to_numpy(), rsi(close.dropna(), period=period).dropna().to_numpy()
    )


def test_rsi_trailing_nan_ignored(ohlc):
    """A delisted symbol (trailing NaN) gets values up to its last real bar."""
    close = ohlc.close.copy()
    close.iloc[200:] = np.nan

    result = rsi(close, period=14)

    assert result.iloc[14:200].notna().all()
    assert result.iloc[200:].isna().all()


def test_rsi_interior_gap_bridged(ohlc):
    """Bars either side of a halt are treated as consecutive."""
    close = ohlc.close.copy()
    close.iloc[100:110] = np.nan

    result = rsi(close, period=14)

    assert result.iloc[100:110].isna().all()
    np.testing.assert_allclose(
        result.dropna().to_numpy(), rsi(close.dropna(), period=14).dropna().to_numpy()
    )


def test_rsi_all_nan_input_is_all_nan():
    result = rsi(pd.Series([np.nan] * 10), period=2)
    assert result.isna().all()


def test_rsi_too_few_valid_bars_is_all_nan():
    close = pd.Series([np.nan] * 10 + [100.0, 101.0])
    result = rsi(close, period=2)
    assert result.isna().all()


# ---------------------------------------------------------------------------
# detrended_rsi
# ---------------------------------------------------------------------------

def test_detrended_rsi_warmup(ohlc):
    short_period, long_period, regression_period = 2, 20, 100
    result = detrended_rsi(ohlc.close, short_period, long_period, regression_period)

    front_bad = long_period + regression_period - 1
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_detrended_rsi_ndarray_input_returns_ndarray(ohlc):
    result = detrended_rsi(ohlc.close.to_numpy(), 2, 20, 100)
    assert isinstance(result, np.ndarray)


def test_detrended_rsi_leading_nan_computed_on_valid_bars(ohlc):
    close = ohlc.close.copy()
    close.iloc[:50] = np.nan

    result = detrended_rsi(close, 2, 20, 100)

    assert result.iloc[:50].isna().all()
    assert result.notna().any()
    np.testing.assert_allclose(
        result.dropna().to_numpy(), detrended_rsi(close.dropna(), 2, 20, 100).dropna().to_numpy()
    )


# ---------------------------------------------------------------------------
# trend
# ---------------------------------------------------------------------------

def test_trend_invalid_kind_raises(ohlc):
    with pytest.raises(ValueError, match="kind must be"):
        trend(ohlc.close, ohlc.high, ohlc.low, kind="bogus")


def test_trend_warmup_and_bounds(ohlc):
    lookback, atr_length = 20, 252
    result = trend(ohlc.close, ohlc.high, ohlc.low, kind="linear", lookback=lookback, atr_length=atr_length)

    front_bad = max(lookback - 1, atr_length)
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()
    assert result.iloc[front_bad:].between(-50, 50).all()


@pytest.mark.parametrize("kind", ["linear", "quadratic", "cubic"])
def test_trend_kinds_run(ohlc, kind):
    result = trend(ohlc.close, ohlc.high, ohlc.low, kind=kind, lookback=20, atr_length=252)
    assert result.iloc[252:].notna().all()


def test_trend_reference_small_example():
    close = np.array([100.0, 105.0, 110.0, 108.0])
    high = np.array([101.0, 107.0, 112.0, 110.0])
    low = np.array([99.0, 103.0, 108.0, 106.0])

    lookback, atr_length = 3, 3
    result = trend(close, high, low, kind="linear", lookback=lookback, atr_length=atr_length)

    front_bad = max(lookback - 1, atr_length)
    assert np.isnan(result[:front_bad]).all()

    c1, _, _ = legendre_3(lookback)
    log_close = np.log(close)
    window = log_close[1:4]
    dot_prod = np.dot(window, c1)

    atr_vals = atr_log(high, low, close, atr_length).to_numpy()
    k = lookback - 1
    value = dot_prod * 2.0 / (atr_vals[3] * k + 1e-60)

    diff_y = window - window.mean()
    yss = np.sum(diff_y**2)
    rss = np.sum((diff_y - dot_prod * c1) ** 2)
    rsq = max(1.0 - rss / (yss + 1e-60), 0.0)

    expected = 100 * norm.cdf(value * rsq) - 50
    assert result[3] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# price_intensity
# ---------------------------------------------------------------------------

def test_price_intensity_no_warmup(ohlc):
    result = price_intensity(ohlc.open, ohlc.high, ohlc.low, ohlc.close, n_to_smooth=10)
    assert result.notna().all()
    assert result.between(-50, 50).all()


def test_price_intensity_ndarray_input_returns_ndarray(ohlc):
    result = price_intensity(
        ohlc.open.to_numpy(), ohlc.high.to_numpy(), ohlc.low.to_numpy(), ohlc.close.to_numpy()
    )
    assert isinstance(result, np.ndarray)


def test_price_intensity_reference_small_example_smoothed():
    open_ = np.array([10.0, 11.0, 9.0])
    high = np.array([12.0, 12.0, 11.0])
    low = np.array([9.0, 10.0, 8.0])
    close = np.array([11.0, 9.0, 10.0])

    result = price_intensity(open_, high, low, close, n_to_smooth=2)

    smoothed = np.array([1 / 3, -5 / 9, 1 / 27])
    expected = 100 * norm.cdf(0.8 * np.sqrt(2) * smoothed) - 50
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_price_intensity_reference_small_example_unsmoothed():
    open_ = np.array([10.0, 11.0, 9.0])
    high = np.array([12.0, 12.0, 11.0])
    low = np.array([9.0, 10.0, 8.0])
    close = np.array([11.0, 9.0, 10.0])

    result = price_intensity(open_, high, low, close, n_to_smooth=1)

    raw = np.array([1 / 3, -1.0, 1 / 3])
    expected = 100 * norm.cdf(0.8 * raw) - 50
    np.testing.assert_allclose(result, expected, rtol=1e-6)


# ---------------------------------------------------------------------------
# stochastic
# ---------------------------------------------------------------------------

def test_stochastic_warmup_and_bounds(ohlc):
    lookback = 20
    result = stochastic(ohlc.high, ohlc.low, ohlc.close, lookback=lookback, n_to_smooth=1)
    assert result.iloc[: lookback - 1].isna().all()
    assert result.iloc[lookback - 1 :].notna().all()
    assert result.iloc[lookback - 1 :].between(0, 100).all()


def test_stochastic_invalid_n_to_smooth_raises(ohlc):
    with pytest.raises(ValueError, match="n_to_smooth must be"):
        stochastic(ohlc.high, ohlc.low, ohlc.close, n_to_smooth=3)


def test_stochastic_ndarray_input_returns_ndarray(ohlc):
    result = stochastic(ohlc.high.to_numpy(), ohlc.low.to_numpy(), ohlc.close.to_numpy())
    assert isinstance(result, np.ndarray)


def test_stochastic_reference_small_example():
    close = np.array([10.0, 12.0, 11.0, 14.0, 13.0])
    high = np.array([11.0, 13.0, 12.0, 15.0, 14.0])
    low = np.array([9.0, 11.0, 10.0, 13.0, 12.0])
    lookback = 3

    raw = stochastic(high, low, close, lookback=lookback, n_to_smooth=0)
    np.testing.assert_allclose(raw[2:], [50.0, 80.0, 60.0])
    assert np.isnan(raw[:2]).all()

    k = stochastic(high, low, close, lookback=lookback, n_to_smooth=1)
    np.testing.assert_allclose(k[2:], [50.0, 60.0, 60.0])


# ---------------------------------------------------------------------------
# stochastic_rsi
# ---------------------------------------------------------------------------

def test_stochastic_rsi_warmup_and_bounds(ohlc):
    rsi_lookback, stoch_lookback = 14, 14
    result = stochastic_rsi(ohlc.close, rsi_lookback=rsi_lookback, stoch_lookback=stoch_lookback, n_to_smooth=10)

    front_bad = rsi_lookback + stoch_lookback - 1
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()
    assert result.iloc[front_bad:].between(0, 100).all()


def test_stochastic_rsi_ndarray_input_returns_ndarray(ohlc):
    result = stochastic_rsi(ohlc.close.to_numpy())
    assert isinstance(result, np.ndarray)


def test_stochastic_rsi_leading_nan_computed_on_valid_bars(ohlc):
    close = ohlc.close.copy()
    close.iloc[:50] = np.nan

    result = stochastic_rsi(close, rsi_lookback=14, stoch_lookback=14, n_to_smooth=10)

    assert result.iloc[:50].isna().all()
    assert result.notna().any()
    np.testing.assert_allclose(
        result.dropna().to_numpy(),
        stochastic_rsi(close.dropna(), 14, 14, 10).dropna().to_numpy(),
    )


# ---------------------------------------------------------------------------
# ma_diff
# ---------------------------------------------------------------------------

def test_ma_diff_warmup_and_bounds(ohlc):
    short_length, long_length, lag = 10, 100, 10
    result = ma_diff(ohlc.close, ohlc.high, ohlc.low, short_length, long_length, lag)

    front_bad = long_length + lag
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()
    assert result.iloc[front_bad:].between(-50, 50).all()


def test_ma_diff_ndarray_input_returns_ndarray(ohlc):
    result = ma_diff(ohlc.close.to_numpy(), ohlc.high.to_numpy(), ohlc.low.to_numpy())
    assert isinstance(result, np.ndarray)


def test_ma_diff_reference_small_example():
    close = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    high = close + 1.0
    low = close - 1.0
    short_length, long_length, lag = 2, 3, 0

    result = ma_diff(close, high, low, short_length, long_length, lag)

    front_bad = long_length + lag
    assert np.isnan(result[:front_bad]).all()

    # True range is constant (=2) by construction, so atr_linear == 2 everywhere defined.
    long_ma = np.mean(close[1:4])
    short_ma = np.mean(close[2:4])
    center_diff = 0.5 * (long_length - 1) + lag - 0.5 * (short_length - 1)
    denom = np.sqrt(abs(center_diff)) * 2.0
    expected = 100 * norm.cdf(1.5 * (short_ma - long_ma) / denom) - 50
    assert result[front_bad] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# macd
# ---------------------------------------------------------------------------

def test_macd_warmup_and_bounds(ohlc):
    short_length, long_length, n_to_smooth = 10, 100, 5
    result = macd(ohlc.close, ohlc.high, ohlc.low, short_length, long_length, n_to_smooth)

    front_bad = long_length + n_to_smooth
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_macd_ndarray_input_returns_ndarray(ohlc):
    result = macd(ohlc.close.to_numpy(), ohlc.high.to_numpy(), ohlc.low.to_numpy())
    assert isinstance(result, np.ndarray)


def test_macd_reference_small_example():
    close = np.array([10.0, 11.0, 12.0, 13.0])
    high = close + 1.0
    low = close - 1.0
    short_length, long_length, n_to_smooth = 2, 3, 0

    result = macd(close, high, low, short_length, long_length, n_to_smooth)

    front_bad = long_length + n_to_smooth
    assert np.isnan(result[:front_bad]).all()

    long_alpha = 2.0 / (long_length + 1.0)
    short_alpha = 2.0 / (short_length + 1.0)
    long_sum = short_sum = close[0]
    for icase in range(1, len(close)):
        long_sum = long_alpha * close[icase] + (1.0 - long_alpha) * long_sum
        short_sum = short_alpha * close[icase] + (1.0 - short_alpha) * short_sum

    # True range is constant (=2) by construction, so atr_val == 2 for every icase.
    center_diff = 0.5 * (long_length - 1) - 0.5 * (short_length - 1)
    denom = np.sqrt(abs(center_diff)) * 2.0 + 1e-15
    expected = 100 * norm.cdf((short_sum - long_sum) / denom) - 50
    assert result[front_bad] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# ppo
# ---------------------------------------------------------------------------

def test_ppo_warmup_and_bounds(ohlc):
    short_length, long_length, n_to_smooth = 10, 100, 5
    result = ppo(ohlc.close, short_length, long_length, n_to_smooth)

    front_bad = long_length + n_to_smooth
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_ppo_ndarray_input_returns_ndarray(ohlc):
    result = ppo(ohlc.close.to_numpy())
    assert isinstance(result, np.ndarray)


def test_ppo_reference_small_example():
    close = np.array([10.0, 11.0, 12.0, 13.0])
    short_length, long_length, n_to_smooth = 2, 3, 0

    result = ppo(close, short_length, long_length, n_to_smooth)

    front_bad = long_length + n_to_smooth
    assert np.isnan(result[:front_bad]).all()

    long_alpha = 2.0 / (long_length + 1.0)
    short_alpha = 2.0 / (short_length + 1.0)
    long_sum = short_sum = close[0]
    for icase in range(1, len(close)):
        long_sum = long_alpha * close[icase] + (1.0 - long_alpha) * long_sum
        short_sum = short_alpha * close[icase] + (1.0 - short_alpha) * short_sum

    raw = 100 * (short_sum - long_sum) / (long_sum + 1e-15)
    expected = 100 * norm.cdf(0.2 * raw) - 50
    assert result[front_bad] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# adx
# ---------------------------------------------------------------------------

def test_adx_warmup_and_bounds(ohlc):
    lookback = 14
    result = adx(ohlc.high, ohlc.low, ohlc.close, lookback=lookback)

    front_bad = 2 * lookback - 1
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()
    assert result.iloc[front_bad:].between(0, 100).all()


def test_adx_series_too_short_is_all_nan():
    n = 10
    close = pd.Series(np.linspace(100, 110, n))
    result = adx(close + 1, close - 1, close, lookback=14)
    assert result.isna().all()


def test_adx_ndarray_input_returns_ndarray(ohlc):
    result = adx(ohlc.high.to_numpy(), ohlc.low.to_numpy(), ohlc.close.to_numpy())
    assert isinstance(result, np.ndarray)


# ---------------------------------------------------------------------------
# aroon
# ---------------------------------------------------------------------------

def test_aroon_invalid_kind_raises(ohlc):
    with pytest.raises(ValueError, match="kind must be"):
        aroon(ohlc.high, ohlc.low, kind="bogus")


def test_aroon_warmup_and_bounds(ohlc):
    lookback = 100
    for kind, bounds in [("up", (0, 100)), ("down", (0, 100)), ("diff", (-100, 100))]:
        result = aroon(ohlc.high, ohlc.low, kind=kind, lookback=lookback)
        assert result.iloc[:lookback].isna().all()
        assert result.iloc[lookback:].notna().all()
        assert result.iloc[lookback:].between(*bounds).all()


def test_aroon_ndarray_input_returns_ndarray(ohlc):
    result = aroon(ohlc.high.to_numpy(), ohlc.low.to_numpy())
    assert isinstance(result, np.ndarray)


def test_aroon_reference_small_example():
    high = np.array([10.0, 12.0, 11.0, 9.0, 13.0, 8.0])
    low = np.array([5.0, 6.0, 4.0, 3.0, 7.0, 2.0])
    lookback = 3

    up = aroon(high, low, kind="up", lookback=lookback)
    down = aroon(high, low, kind="down", lookback=lookback)
    diff = aroon(high, low, kind="diff", lookback=lookback)

    np.testing.assert_allclose(up[3:], [100 / 3, 100.0, 200 / 3])
    np.testing.assert_allclose(down[3:], [100.0, 200 / 3, 100.0])
    np.testing.assert_allclose(diff[3:], [-200 / 3, 100 / 3, -100 / 3])


# ---------------------------------------------------------------------------
# parameter validation and empty input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind, minimum", [("linear", 2), ("quadratic", 3), ("cubic", 4)])
def test_trend_lookback_below_polynomial_order_raises(ohlc, kind, minimum):
    with pytest.raises(ValueError, match=f"lookback must be >= {minimum}"):
        trend(ohlc.close, ohlc.high, ohlc.low, kind=kind, lookback=minimum - 1, atr_length=20)
    result = trend(ohlc.close, ohlc.high, ohlc.low, kind=kind, lookback=minimum, atr_length=20)
    assert result.notna().any()


@pytest.mark.parametrize("call", [
    lambda d: detrended_rsi(d.close, short_period=1),
    lambda d: detrended_rsi(d.close, long_period=1),
    lambda d: detrended_rsi(d.close, regression_period=1),
    lambda d: stochastic_rsi(d.close, rsi_lookback=1),
    lambda d: stochastic_rsi(d.close, stoch_lookback=1),
    lambda d: linear_per_atr(d.open, d.high, d.low, d.close, lookback=1),
    lambda d: adx(d.high, d.low, d.close, lookback=0),
    lambda d: aroon(d.high, d.low, lookback=0),
])
def test_lookback_lower_bounds_raise(ohlc, call):
    with pytest.raises(ValueError, match="must be >="):
        call(ohlc)


def test_price_intensity_empty_input():
    empty = np.array([])
    assert len(price_intensity(empty, empty, empty, empty)) == 0


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"short_length": 0}, "short_length must be >= 1"),
        ({"long_length": 0}, "long_length must be >= 1"),
        ({"lag": -1}, "lag must be >= 0"),
        # the short window would start before bar 0 and wrap around
        ({"short_length": 20, "long_length": 10, "lag": 0}, "short_length must be <= long_length"),
    ],
)
def test_ma_diff_invalid_params_raise(ohlc, kwargs, match):
    with pytest.raises(ValueError, match=match):
        ma_diff(ohlc.close, ohlc.high, ohlc.low, **kwargs)


def test_ma_diff_short_equal_to_long_plus_lag_is_valid(ohlc):
    result = ma_diff(ohlc.close, ohlc.high, ohlc.low, short_length=20, long_length=10, lag=10)
    assert result.iloc[:20].isna().all()
    assert result.iloc[20:].notna().all()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"short_length": 0}, "short_length must be >= 1"),
        ({"long_length": 0}, "long_length must be >= 1"),
        ({"n_to_smooth": -1}, "n_to_smooth must be >= 0"),
    ],
)
def test_macd_ppo_invalid_lengths_raise(ohlc, kwargs, match):
    with pytest.raises(ValueError, match=match):
        macd(ohlc.close, ohlc.high, ohlc.low, **kwargs)
    with pytest.raises(ValueError, match=match):
        ppo(ohlc.close, **kwargs)
