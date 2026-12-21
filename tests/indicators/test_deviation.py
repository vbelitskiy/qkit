import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from qkit.indicators.deviation import cmma, deviation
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


def test_warmup_and_bounds(ohlc):
    price_lookback, atr_lookback = 10, 252
    result = cmma(ohlc.high, ohlc.low, ohlc.close, price_lookback=price_lookback, atr_lookback=atr_lookback)

    front_bad = max(price_lookback, atr_lookback)
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()
    assert result.iloc[front_bad:].between(-50, 50).all()


def test_ndarray_input_returns_ndarray(ohlc):
    result = cmma(ohlc.high.to_numpy(), ohlc.low.to_numpy(), ohlc.close.to_numpy())
    assert isinstance(result, np.ndarray)


def test_reference_small_example():
    close = np.array([100.0, 105.0, 110.0])
    high = np.array([101.0, 107.0, 112.0])
    low = np.array([99.0, 103.0, 108.0])

    price_lookback, atr_lookback = 2, 2
    result = cmma(high, low, close, price_lookback=price_lookback, atr_lookback=atr_lookback)

    assert np.isnan(result[:2]).all()

    log_close = np.log(close)
    ma2 = log_close[:2].mean()

    ratio1 = max(high[1] / low[1], high[1] / close[0], close[0] / low[1])
    ratio2 = max(high[2] / low[2], high[2] / close[1], close[1] / low[2])
    atr2 = np.mean([np.log(ratio1), np.log(ratio2)])

    denom = atr2 * np.sqrt(price_lookback + 1)
    expected2 = 100 * norm.cdf((log_close[2] - ma2) / denom) - 50

    assert result[2] == pytest.approx(expected2)


# ---------------------------------------------------------------------------
# deviation
# ---------------------------------------------------------------------------

def test_deviation_invalid_kind_raises(ohlc):
    with pytest.raises(ValueError, match="kind must be"):
        deviation(ohlc.close, kind="bogus")


@pytest.mark.parametrize(
    "kind, min_lookback", [("linear", 3), ("quadratic", 4), ("cubic", 5)]
)
def test_deviation_lookback_too_short_raises(ohlc, kind, min_lookback):
    with pytest.raises(ValueError, match="lookback must be"):
        deviation(ohlc.close, kind=kind, lookback=min_lookback - 1)


@pytest.mark.parametrize(
    "kind, lookback", [("linear", 3), ("quadratic", 4), ("cubic", 5), ("linear", 20)]
)
def test_deviation_warmup_and_bounds(ohlc, kind, lookback):
    result = deviation(ohlc.close, kind=kind, lookback=lookback)

    front_bad = lookback - 1
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()
    assert result.iloc[front_bad:].between(-50, 50).all()


def test_deviation_ndarray_input_returns_ndarray(ohlc):
    result = deviation(ohlc.close.to_numpy(), kind="linear", lookback=20)
    assert isinstance(result, np.ndarray)


def test_deviation_reference_small_example_linear():
    close = np.array([100.0, 105.0, 110.0, 108.0, 115.0])
    lookback = 3

    result = deviation(close, kind="linear", lookback=lookback)

    front_bad = lookback - 1
    assert np.isnan(result[:front_bad]).all()

    leg1, _, _ = legendre_3(lookback)
    log_close = np.log(close)

    for icase in range(front_bad, len(close)):
        window = log_close[icase - lookback + 1 : icase + 1]
        pred = window.mean() + np.dot(window, leg1) * leg1
        resid = window - pred
        denom = np.sqrt(np.mean(resid**2)) + 1e-60
        expected = 100 * norm.cdf(0.6 * resid[-1] / denom) - 50
        assert result[icase] == pytest.approx(expected)


def test_deviation_perfect_fit_is_zero():
    # A pure linear sequence in log-space is fit exactly by the linear (constant +
    # c1) component, so the RMS residual and the current-bar residual are both 0,
    # yielding output == 0 (the C++ "neutral value" branch for denom == 0).
    close = np.exp(np.linspace(0.0, 1.0, 6))
    result = deviation(close, kind="linear", lookback=3)

    front_bad = 3 - 1
    np.testing.assert_allclose(result[front_bad:], 0.0, atol=1e-10)


@pytest.mark.parametrize("kind", ["linear", "quadratic", "cubic"])
def test_deviation_kinds_run(ohlc, kind):
    min_lookback = {"linear": 3, "quadratic": 4, "cubic": 5}[kind]
    result = deviation(ohlc.close, kind=kind, lookback=min_lookback)
    assert result.iloc[min_lookback - 1 :].notna().all()
    assert result.iloc[min_lookback - 1 :].between(-50, 50).all()
