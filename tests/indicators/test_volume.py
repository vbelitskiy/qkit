import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from qkit.indicators.volume import (
    intraday_intensity,
    normalized_obv,
    normalized_volume_index,
    price_volume_fit,
    reactivity,
    vw_ma_ratio,
    volume_momentum,
)


@pytest.fixture
def ohlcv():
    rng = np.random.default_rng(42)
    n = 400
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    volume = rng.integers(100_000, 1_000_000, n).astype(float)
    index = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


# ---------------------------------------------------------------------------
# intraday_intensity
# ---------------------------------------------------------------------------

def test_ii_invalid_kind_raises(ohlcv):
    with pytest.raises(ValueError, match="kind must be"):
        intraday_intensity(ohlcv.high, ohlcv.low, ohlcv.close, ohlcv.volume, kind="bad")


def test_ii_warmup_and_no_nan_after(ohlcv):
    lb = 21
    result = intraday_intensity(ohlcv.high, ohlcv.low, ohlcv.close, ohlcv.volume, lookback=lb)
    front_bad = lb - 1
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_cmf_warmup_and_no_nan_after(ohlcv):
    lb = 21
    result = intraday_intensity(
        ohlcv.high, ohlcv.low, ohlcv.close, ohlcv.volume, lookback=lb, kind="cmf"
    )
    front_bad = lb - 1
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_ii_ndarray_returns_ndarray(ohlcv):
    result = intraday_intensity(
        ohlcv.high.to_numpy(), ohlcv.low.to_numpy(),
        ohlcv.close.to_numpy(), ohlcv.volume.to_numpy(),
    )
    assert isinstance(result, np.ndarray)


def test_ii_reference_values(ohlcv):
    """Cross-check a subset of bars against the manual formula."""
    lb = 10
    n_smooth = 20
    h, l, c, v = (ohlcv[k].to_numpy() for k in ("high", "low", "close", "volume"))
    result = intraday_intensity(h, l, c, v, lookback=lb, kind="ii", n_to_smooth=n_smooth)

    alpha = 2.0 / (n_smooth + 1.0)
    raw_ii = np.where(h - l > 0, 100.0 * (2*c - h - l) / (h - l) * v, 0.0)
    n = len(c)

    # Manual EMA of volume (adjust=False)
    vol_ema = np.empty(n)
    vol_ema[0] = v[0]
    for i in range(1, n):
        vol_ema[i] = alpha * v[i] + (1 - alpha) * vol_ema[i - 1]

    front_bad = lb - 1
    for icase in range(front_bad, front_bad + 20):
        sma_ii = np.mean(raw_ii[icase - lb + 1 : icase + 1])
        expected = sma_ii / vol_ema[icase]
        assert result[icase] == pytest.approx(expected, rel=1e-9)


def test_cmf_reference_values(ohlcv):
    """CMF = sum(raw_II) / sum(vol) over the same window."""
    lb = 10
    h, l, c, v = (ohlcv[k].to_numpy() for k in ("high", "low", "close", "volume"))
    result = intraday_intensity(h, l, c, v, lookback=lb, kind="cmf")
    raw_ii = np.where(h - l > 0, 100.0 * (2*c - h - l) / (h - l) * v, 0.0)

    front_bad = lb - 1
    for icase in range(front_bad, front_bad + 20):
        expected = np.sum(raw_ii[icase - lb + 1 : icase + 1]) / np.sum(v[icase - lb + 1 : icase + 1])
        assert result[icase] == pytest.approx(expected, rel=1e-9)


def test_ii_leading_zero_volume(ohlcv):
    """Leading zero-volume bars push the warm-up forward."""
    zero_prefix = 10
    v = ohlcv.volume.copy()
    v.iloc[:zero_prefix] = 0.0

    lb = 5
    result = intraday_intensity(ohlcv.high, ohlcv.low, ohlcv.close, v, lookback=lb)
    front_bad = zero_prefix + lb - 1
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


# ---------------------------------------------------------------------------
# reactivity
# ---------------------------------------------------------------------------

def test_reactivity_warmup_and_no_nan_after(ohlcv):
    lb = 10
    result = reactivity(ohlcv.high, ohlcv.low, ohlcv.close, ohlcv.volume, lookback=lb)
    front_bad = lb
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_reactivity_bounds(ohlcv):
    result = reactivity(ohlcv.high, ohlcv.low, ohlcv.close, ohlcv.volume)
    assert result.dropna().between(-50, 50).all()


def test_reactivity_ndarray_returns_ndarray(ohlcv):
    result = reactivity(
        ohlcv.high.to_numpy(), ohlcv.low.to_numpy(),
        ohlcv.close.to_numpy(), ohlcv.volume.to_numpy(),
    )
    assert isinstance(result, np.ndarray)


def test_reactivity_reference_values(ohlcv):
    """Manual bar-by-bar computation for a short run."""
    lb, mult = 5, 4
    h, l, c, v = (ohlcv[k].to_numpy() for k in ("high", "low", "close", "volume"))
    result = reactivity(h, l, c, v, lookback=lb, mult=mult)

    alpha = 2.0 / (lb * mult + 1.0)
    # Replicate the C++ warmup exactly
    highest = h[0]
    lowest = l[0]
    sr = highest - lowest
    sv = float(v[0])
    for i in range(1, lb):
        if h[i] > highest:
            highest = h[i]
        if l[i] < lowest:
            lowest = l[i]
        sr = alpha * (highest - lowest) + (1 - alpha) * sr
        sv = alpha * v[i] + (1 - alpha) * sv

    for icase in range(lb, lb + 10):
        highest = h[icase]
        lowest = l[icase]
        for k in range(1, lb + 1):
            if h[icase - k] > highest:
                highest = h[icase - k]
            if l[icase - k] < lowest:
                lowest = l[icase - k]
        sr = alpha * (highest - lowest) + (1 - alpha) * sr
        sv = alpha * v[icase] + (1 - alpha) * sv
        if v[icase] > 0.0 and sv > 0.0:
            ar = (highest - lowest) / (sr + 1e-60) / (v[icase] / sv)
        else:
            ar = 1.0
        scaled = ar * (c[icase] - c[icase - lb]) / (sr + 1e-60)
        expected = 100.0 * norm.cdf(0.6 * scaled) - 50.0
        assert result[icase] == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# price_volume_fit
# ---------------------------------------------------------------------------

def test_pvfit_warmup_and_no_nan_after(ohlcv):
    lb = 20
    result = price_volume_fit(ohlcv.close, ohlcv.volume, lookback=lb)
    front_bad = lb - 1
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_pvfit_bounds(ohlcv):
    result = price_volume_fit(ohlcv.close, ohlcv.volume)
    assert result.dropna().between(-50, 50).all()


def test_pvfit_ndarray_returns_ndarray(ohlcv):
    result = price_volume_fit(ohlcv.close.to_numpy(), ohlcv.volume.to_numpy())
    assert isinstance(result, np.ndarray)


def test_pvfit_reference_values(ohlcv):
    """Match manual OLS slope formula."""
    lb = 10
    c, v = ohlcv.close.to_numpy(), ohlcv.volume.to_numpy()
    result = price_volume_fit(c, v, lookback=lb)
    lv = np.log(v + 1.0)
    lc = np.log(c)

    front_bad = lb - 1
    for icase in range(front_bad, front_bad + 15):
        win_lv = lv[icase - lb + 1 : icase + 1]
        win_lc = lc[icase - lb + 1 : icase + 1]
        xmean = win_lv.mean()
        ymean = win_lc.mean()
        xss = np.sum((win_lv - xmean) ** 2)
        xy = np.sum((win_lv - xmean) * (win_lc - ymean))
        coef = xy / (xss + 1e-30)
        expected = 100.0 * norm.cdf(9.0 * coef) - 50.0
        assert result[icase] == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# vw_ma_ratio
# ---------------------------------------------------------------------------

def test_vwmar_warmup_and_no_nan_after(ohlcv):
    lb = 20
    result = vw_ma_ratio(ohlcv.close, ohlcv.volume, lookback=lb)
    front_bad = lb - 1
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_vwmar_bounds(ohlcv):
    result = vw_ma_ratio(ohlcv.close, ohlcv.volume)
    assert result.dropna().between(-50, 50).all()


def test_vwmar_ndarray_returns_ndarray(ohlcv):
    result = vw_ma_ratio(ohlcv.close.to_numpy(), ohlcv.volume.to_numpy())
    assert isinstance(result, np.ndarray)


def test_vwmar_reference_values(ohlcv):
    """VWR = 1000 * log(VWMA/SMA) / sqrt(lookback), then norm CDF."""
    lb = 10
    c, v = ohlcv.close.to_numpy(), ohlcv.volume.to_numpy()
    result = vw_ma_ratio(c, v, lookback=lb)

    front_bad = lb - 1
    for icase in range(front_bad, front_bad + 15):
        win_c = c[icase - lb + 1 : icase + 1]
        win_v = v[icase - lb + 1 : icase + 1]
        vwma = np.sum(win_v * win_c) / np.sum(win_v)
        sma = np.mean(win_c)
        raw = 1000.0 * np.log(vwma / sma) / np.sqrt(lb)
        expected = 100.0 * norm.cdf(raw) - 50.0
        assert result[icase] == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# normalized_obv
# ---------------------------------------------------------------------------

def test_nobv_warmup_and_no_nan_after(ohlcv):
    lb = 50
    result = normalized_obv(ohlcv.close, ohlcv.volume, lookback=lb)
    front_bad = lb
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_nobv_bounds(ohlcv):
    result = normalized_obv(ohlcv.close, ohlcv.volume)
    assert result.dropna().between(-50, 50).all()


def test_nobv_ndarray_returns_ndarray(ohlcv):
    result = normalized_obv(ohlcv.close.to_numpy(), ohlcv.volume.to_numpy())
    assert isinstance(result, np.ndarray)


def test_nobv_reference_values(ohlcv):
    """Match manual signed-volume formula."""
    lb = 20
    c, v = ohlcv.close.to_numpy(), ohlcv.volume.to_numpy()
    result = normalized_obv(c, v, lookback=lb)

    front_bad = lb
    for icase in range(front_bad, front_bad + 15):
        signed = 0.0
        total = 0.0
        for i in range(lb):
            total += v[icase - i]
            if c[icase - i] > c[icase - i - 1]:
                signed += v[icase - i]
            elif c[icase - i] < c[icase - i - 1]:
                signed -= v[icase - i]
        ratio = signed / total
        expected = 100.0 * norm.cdf(0.6 * np.sqrt(lb) * ratio) - 50.0
        assert result[icase] == pytest.approx(expected, rel=1e-9)


def test_delta_obv_warmup(ohlcv):
    lb, delta = 20, 5
    result = normalized_obv(ohlcv.close, ohlcv.volume, lookback=lb, delta_length=delta)
    front_bad = lb + delta
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_delta_obv_is_difference_of_nobv(ohlcv):
    lb, delta = 20, 5
    nobv = normalized_obv(ohlcv.close, ohlcv.volume, lookback=lb)
    dobv = normalized_obv(ohlcv.close, ohlcv.volume, lookback=lb, delta_length=delta)
    front_bad = lb + delta
    expected = nobv.iloc[front_bad:] - nobv.shift(delta).iloc[front_bad:]
    np.testing.assert_allclose(dobv.iloc[front_bad:].to_numpy(), expected.to_numpy(), rtol=1e-9)


# ---------------------------------------------------------------------------
# normalized_volume_index
# ---------------------------------------------------------------------------

def test_nvi_invalid_kind_raises(ohlcv):
    with pytest.raises(ValueError, match="kind must be"):
        normalized_volume_index(ohlcv.close, ohlcv.volume, kind="bad")


@pytest.mark.parametrize("kind", ["pvi", "nvi"])
def test_nvi_warmup_and_no_nan_after(ohlcv, kind):
    lb = 50
    vol_len = max(2 * lb, 250)
    result = normalized_volume_index(ohlcv.close, ohlcv.volume, lookback=lb, kind=kind)
    front_bad = vol_len
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


@pytest.mark.parametrize("kind", ["pvi", "nvi"])
def test_nvi_bounds(ohlcv, kind):
    result = normalized_volume_index(ohlcv.close, ohlcv.volume, kind=kind)
    assert result.dropna().between(-50, 50).all()


def test_nvi_ndarray_returns_ndarray(ohlcv):
    result = normalized_volume_index(ohlcv.close.to_numpy(), ohlcv.volume.to_numpy())
    assert isinstance(result, np.ndarray)


@pytest.mark.parametrize("kind", ["pvi", "nvi"])
def test_nvi_reference_values(ohlcv, kind):
    """Match manual formula for a few bars."""
    lb = 50
    vol_len = max(2 * lb, 250)
    c, v = ohlcv.close.to_numpy(), ohlcv.volume.to_numpy()
    result = normalized_volume_index(c, v, lookback=lb, kind=kind)
    log_ret = np.log(c[1:] / c[:-1])  # log_ret[i] = log(c[i+1]/c[i]) for 0-indexed close

    front_bad = vol_len
    for icase in range(front_bad, front_bad + 5):
        # Compute raw: sum log-returns for bars where vol condition holds in lookback window
        raw = 0.0
        for i in range(lb):
            # C++ uses close[icase-i] vs close[icase-i-1] and volume[icase-i] vs volume[icase-i-1]
            if kind == "pvi":
                cond = v[icase - i] > v[icase - i - 1]
            else:
                cond = v[icase - i] < v[icase - i - 1]
            if cond:
                raw += np.log(c[icase - i] / c[icase - i - 1])

        raw /= np.sqrt(lb)

        # Population std of log returns over vol_len window
        win_ret = log_ret[icase - vol_len : icase]  # log_ret[i] maps to close[i+1]/close[i]
        vol_std = np.std(win_ret, ddof=0)

        if vol_std > 0:
            expected = 100.0 * norm.cdf(0.5 * raw / vol_std) - 50.0
        else:
            expected = 0.0
        assert result[icase] == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# volume_momentum
# ---------------------------------------------------------------------------

def test_vmom_mult_too_small_raises(ohlcv):
    with pytest.raises(ValueError, match="mult must be"):
        volume_momentum(ohlcv.volume, short_length=10, mult=1)


def test_vmom_warmup_and_no_nan_after(ohlcv):
    short_length, mult = 10, 10
    result = volume_momentum(ohlcv.volume, short_length=short_length, mult=mult)
    front_bad = short_length * mult - 1
    assert result.iloc[:front_bad].isna().all()
    assert result.iloc[front_bad:].notna().all()


def test_vmom_bounds(ohlcv):
    result = volume_momentum(ohlcv.volume)
    assert result.dropna().between(-50, 50).all()


def test_vmom_ndarray_returns_ndarray(ohlcv):
    result = volume_momentum(ohlcv.volume.to_numpy())
    assert isinstance(result, np.ndarray)


def test_vmom_reference_values(ohlcv):
    """Match manual short/long mean volume formula."""
    short_length, mult = 5, 4
    long_length = short_length * mult
    v = ohlcv.volume.to_numpy()
    result = volume_momentum(v, short_length=short_length, mult=mult)
    denom = mult ** (1.0 / 3.0)

    front_bad = long_length - 1
    for icase in range(front_bad, front_bad + 15):
        short_sum = np.sum(v[icase - short_length + 1 : icase + 1])
        long_sum = short_sum + np.sum(v[icase - long_length + 1 : icase - short_length + 1])
        short_mean = short_sum / short_length
        long_mean = long_sum / long_length
        if short_mean > 0 and long_mean > 0:
            expected = 100.0 * norm.cdf(3.0 * np.log(short_mean / long_mean) / denom) - 50.0
        else:
            expected = 0.0
        assert result[icase] == pytest.approx(expected, rel=1e-9)


def test_ii_flat_bar_no_warning(ohlcv):
    """A bar with high == low contributes 0 without a divide warning."""
    h, l, c, v = (ohlcv[k].to_numpy(copy=True) for k in ("high", "low", "close", "volume"))
    h[100] = l[100] = c[100]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = intraday_intensity(h, l, c, v, lookback=5)
    assert np.isfinite(result[100:]).all()


def test_ii_volume_ema_starts_at_first_volume(ohlcv):
    """Leading zero-volume bars do not drag the volume EMA down: the output
    matches the indicator computed on the bars from the first traded one."""
    h, l, c, v = (ohlcv[k].to_numpy(copy=True) for k in ("high", "low", "close", "volume"))
    first = 50
    v[:first] = 0.0
    kw = {"lookback": 21, "kind": "ii", "n_to_smooth": 100}
    full = intraday_intensity(h, l, c, v, **kw)
    trimmed = intraday_intensity(h[first:], l[first:], c[first:], v[first:], **kw)
    np.testing.assert_allclose(full[first:], trimmed, rtol=1e-12, equal_nan=True)
