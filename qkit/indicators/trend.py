import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter
from scipy.special import ndtr

from qkit.utils.atr import atr_linear, atr_log, true_range
from qkit.utils.legendre import legendre_3
from qkit.utils.smooth import ema as _ema
from qkit.utils.wrap import match_input, scatter_valid, to_series, valid_positions

_LEGENDRE_INDEX = {"linear": 0, "quadratic": 1, "cubic": 2}
_CHUNK_ELEMS = 1 << 19  # ~4 MiB of float64 per window chunk


def _wilder_rsi(values: np.ndarray, length: int) -> np.ndarray:
    """Wilder-smoothed RSI core, NaN before index `length`. Shared by `rsi` and
    `detrended_rsi`. (COMP_VAR.CPP `VAR_RSI`)."""
    n = len(values)
    out = np.full(n, np.nan)
    if n <= length:
        return out

    diff = np.diff(values)
    gains = np.maximum(diff, 0.0)
    losses = np.maximum(-diff, 0.0)

    init_up = (1e-60 + gains[: length - 1].sum()) / (length - 1)
    init_dn = (1e-60 + losses[: length - 1].sum()) / (length - 1)

    alpha = 1.0 / length
    decay = (length - 1.0) / length
    up, _ = lfilter([alpha], [1.0, -decay], gains[length - 1 :], zi=np.array([decay * init_up]))
    dn, _ = lfilter([alpha], [1.0, -decay], losses[length - 1 :], zi=np.array([decay * init_dn]))
    out[length:] = 100.0 * up / (up + dn)
    return out


def rsi(close: pd.Series | np.ndarray, period: int = 2) -> pd.Series | np.ndarray:
    """
    Wilder-style RSI. (COMP_VAR.CPP `VAR_RSI`).

    Parameters
    ----------
    close : pd.Series or np.ndarray
        Close price series.
    period : int, default 2
        Lookback period. Must be >= 2.

    Returns
    -------
    pd.Series or np.ndarray
        RSI in [0, 100]. The first `period` non-NaN bars are NaN.

    Notes
    -----
    NaN bars in `close` (a symbol not yet listed, delisted, or halted) are skipped
    rather than propagated: the RSI is computed on the bars that are actually
    present and realigned to the input index. Bars either side of an interior gap
    are therefore treated as consecutive, so a long halt enters as a single
    bar-to-bar move.
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")

    values = np.asarray(close, dtype=float)
    pos = valid_positions(values)
    out = _wilder_rsi(values[pos], period)
    return match_input(scatter_valid(out, pos, len(values)), close)


def _detrended_rsi(
    values: np.ndarray,
    short_period: int,
    long_period: int,
    regression_period: int,
) -> np.ndarray:
    """Detrended RSI core over a dense (NaN-free) price array."""
    n = len(values)
    out = np.full(n, np.nan)

    warmup = min(long_period + regression_period - 1, n)
    if warmup >= n:
        return out

    short_rsi = _wilder_rsi(values, short_period)
    if short_period == 2:
        short_rsi = -10.0 * np.log(2.0 / (1.0 + 0.00999 * (2.0 * short_rsi - 100.0)) - 1.0)
    long_rsi = _wilder_rsi(values, long_period)

    x_windows = sliding_window_view(long_rsi[long_period:], regression_period)
    y_windows = sliding_window_view(short_rsi[long_period:], regression_period)

    rows = n - warmup
    chunk = max(1, _CHUNK_ELEMS // regression_period)
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        xw = x_windows[start:stop]
        yw = y_windows[start:stop]
        x_mean = xw.mean(axis=1)
        y_mean = yw.mean(axis=1)
        xdiff = xw - x_mean[:, None]
        ydiff = yw - y_mean[:, None]
        coef = np.einsum("ij,ij->i", xdiff, ydiff) / (
            np.einsum("ij,ij->i", xdiff, xdiff) + 1e-60
        )
        out[warmup + start : warmup + stop] = (yw[:, -1] - y_mean) - coef * (
            xw[:, -1] - x_mean
        )

    return out


def detrended_rsi(
    close: pd.Series | np.ndarray,
    short_period: int = 2,
    long_period: int = 20,
    regression_period: int = 252,
) -> pd.Series | np.ndarray:
    """
    Detrended RSI: a short RSI with the trend predicted from a long RSI removed via
    rolling linear regression. (COMP_VAR.CPP `VAR_DETRENDED_RSI`).

    Parameters
    ----------
    close : pd.Series or np.ndarray
        Close price series.
    short_period : int, default 2
        Period of the RSI being detrended. If 2, an inverse-logistic transform is
        applied so its distribution is closer to normal.
    long_period : int, default 20
        Period of the detrending (longer-term) RSI. Should exceed `short_period`.
    regression_period : int, default 252
        Lookback window for the rolling linear regression.

    Returns
    -------
    pd.Series or np.ndarray
        Detrended RSI. The first `long_period + regression_period - 1` non-NaN bars
        are NaN. NaN bars in `close` are skipped, as in `rsi`.
    """
    for name, value in (("short_period", short_period), ("long_period", long_period),
                        ("regression_period", regression_period)):
        if value < 2:
            raise ValueError(f"{name} must be >= 2, got {value}")

    values = np.asarray(close, dtype=float)
    pos = valid_positions(values)
    out = _detrended_rsi(values[pos], short_period, long_period, regression_period)
    return match_input(scatter_valid(out, pos, len(values)), close)


def trend(
    close: pd.Series | np.ndarray,
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    kind: str = "linear",
    lookback: int = 20,
    atr_length: int = 252,
) -> pd.Series | np.ndarray:
    """
    Linear/Quadratic/Cubic Trend: regression of log(close) against a Legendre
    polynomial over the lookback window, normalized by ATR and degraded by R^2.
    (COMP_VAR.CPP `VAR_LINEAR/QUADRATIC/CUBIC_TREND`).

    Parameters
    ----------
    close, high, low : pd.Series or np.ndarray
        Price series.
    kind : {"linear", "quadratic", "cubic"}, default "linear"
        Which Legendre coefficient vector to regress against.
    lookback : int, default 20
        Trend regression window.
    atr_length : int, default 252
        Window for the ATR used to normalize the trend.

    Returns
    -------
    pd.Series or np.ndarray
        Trend indicator in roughly [-50, 50]. The first
        `max(lookback - 1, atr_length)` values are NaN.
    """
    if kind not in _LEGENDRE_INDEX:
        raise ValueError(f"kind must be one of {sorted(_LEGENDRE_INDEX)}, got {kind!r}")
    # A polynomial of order k needs k + 1 points (LEGENDRE_3 is degenerate below that).
    min_lookback = _LEGENDRE_INDEX[kind] + 2
    if lookback < min_lookback:
        raise ValueError(f"lookback must be >= {min_lookback} for kind={kind!r}, got {lookback}")

    close_s = to_series(close)
    n = len(close_s)
    out = np.full(n, np.nan)

    warmup = min(max(lookback - 1, atr_length), n)
    if warmup >= n:
        return match_input(out, close)

    coefs = legendre_3(lookback)[_LEGENDRE_INDEX[kind]]
    k = 2 if lookback == 2 else lookback - 1

    log_close = np.log(close_s.to_numpy())
    atr_vals = atr_log(high, low, close_s, atr_length).to_numpy()

    windows = sliding_window_view(log_close[warmup - lookback + 1 :], lookback)
    rows = n - warmup
    chunk = max(1, _CHUNK_ELEMS // lookback)
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        w = windows[start:stop]
        dot_prod = w @ coefs

        denom = atr_vals[warmup + start : warmup + stop] * k + 1e-60
        value = dot_prod * 2.0 / denom

        diff_y = w - w.mean(axis=1, keepdims=True)
        yss = np.einsum("ij,ij->i", diff_y, diff_y)
        resid = diff_y - dot_prod[:, None] * coefs
        rss = np.einsum("ij,ij->i", resid, resid)
        rsq = np.maximum(1.0 - rss / (yss + 1e-60), 0.0)

        out[warmup + start : warmup + stop] = 100.0 * ndtr(value * rsq) - 50.0

    return match_input(out, close)


def linear_per_atr(
    open_: pd.Series | np.ndarray,
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    lookback: int = 50,
    atr_length: int = 250,
) -> pd.Series | np.ndarray:
    """
    Least-squares linear slope of log(mean OHLC), normalized by ATR.
    SSML book, LINEAR PER ATR variable family.

    Parameters
    ----------
    open_, high, low, close : pd.Series or np.ndarray
        Price series.
    lookback : int, default 50
        Bars for the trend-line fit (HistLength in TSSB).
    atr_length : int, default 250
        Bars for the ATR used to normalize the slope (ATRlength in TSSB).

    Returns
    -------
    pd.Series or np.ndarray
        Price velocity in roughly [-50, 50]. The first
        `max(lookback - 1, atr_length)` values are NaN.
    """
    if lookback < 2:
        raise ValueError(f"lookback must be >= 2, got {lookback}")

    close_s = to_series(close)
    n = len(close_s)
    out = np.full(n, np.nan)

    warmup = min(max(lookback - 1, atr_length), n)
    if warmup >= n:
        return match_input(out, close)

    o = np.asarray(open_, dtype=float)
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close_s, dtype=float)
    log_mean = np.log((o + h + l + c) / 4.0)

    coefs = legendre_3(lookback)[0]  # linear (1st-order) Legendre basis
    atr_vals = atr_log(high, low, close_s, atr_length).to_numpy()
    k = 2 if lookback == 2 else lookback - 1

    dot_prod = np.correlate(log_mean[warmup - lookback + 1 :], coefs, mode="valid")
    denom = atr_vals[warmup:] * k + 1e-60
    out[warmup:] = 100.0 * ndtr(dot_prod * 2.0 / denom) - 50.0

    return match_input(out, close)


def price_intensity(
    open_: pd.Series | np.ndarray,
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    n_to_smooth: int = 10,
) -> pd.Series | np.ndarray:
    """
    Price Intensity: normalized (close - open), optionally exponentially smoothed.
    (COMP_VAR.CPP `VAR_PRICE_INTENSITY`).

    Parameters
    ----------
    open_, high, low, close : pd.Series or np.ndarray
        Price series.
    n_to_smooth : int, default 10
        Exponential smoothing period (rounded to an int, floored at 1). 1 means no
        smoothing.

    Returns
    -------
    pd.Series or np.ndarray
        Price Intensity in roughly [-50, 50]. No NaN warm-up (every bar gets a
        value).
    """
    o = np.asarray(open_, dtype=float)
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    n_to_smooth = max(round(n_to_smooth), 1)
    if n == 0:
        return match_input(np.empty(0), close)

    raw = np.empty(n)
    raw[0] = (c[0] - o[0]) / np.maximum(h[0] - l[0], 1e-60)

    if n > 1:
        prev_close = c[:-1]
        denom = np.maximum.reduce([h[1:] - l[1:], h[1:] - prev_close, prev_close - l[1:]])
        denom = np.maximum(denom, 1e-60)
        raw[1:] = (c[1:] - o[1:]) / denom

    if n_to_smooth > 1:
        raw = _ema(raw, 2.0 / (n_to_smooth + 1.0))

    out = 100.0 * ndtr(0.8 * np.sqrt(n_to_smooth) * raw) - 50.0
    return match_input(out, close)


def stochastic(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    lookback: int = 20,
    n_to_smooth: int = 1,
) -> pd.Series | np.ndarray:
    """
    Stochastic Raw/%K/%D. (COMP_VAR.CPP `VAR_STOCHASTIC`).

    Parameters
    ----------
    high, low, close : pd.Series or np.ndarray
        Price series.
    lookback : int, default 20
        Number of bars in the lookback window (includes the current bar).
    n_to_smooth : {0, 1, 2}, default 1
        Number of smoothing passes: 0 for raw (unsmoothed), 1 for %K, 2 for %D.

    Returns
    -------
    pd.Series or np.ndarray
        Stochastic in [0, 100]. The first `lookback - 1` values are NaN.
    """
    if n_to_smooth not in (0, 1, 2):
        raise ValueError(f"n_to_smooth must be 0, 1, or 2, got {n_to_smooth}")

    c = np.asarray(close, dtype=float)
    n = len(c)
    out = np.full(n, np.nan)

    warmup = min(lookback - 1, n)
    if warmup >= n:
        return match_input(out, close)

    high_max = to_series(high).rolling(lookback).max().to_numpy()[warmup:]
    low_min = to_series(low).rolling(lookback).min().to_numpy()[warmup:]
    vals = (c[warmup:] - low_min) / (high_max - low_min + 1e-60)

    if n_to_smooth >= 1:
        vals = _ema(vals, 1.0 / 3.0)
    if n_to_smooth == 2 and len(vals) > 1:
        vals = vals.copy()
        vals[1:] = _ema(vals[1:], 1.0 / 3.0)

    out[warmup:] = 100.0 * vals
    return match_input(out, close)


def _stochastic_rsi(
    values: np.ndarray,
    rsi_lookback: int,
    stoch_lookback: int,
    n_to_smooth: int,
) -> np.ndarray:
    """Stochastic RSI core over a dense (NaN-free) price array."""
    n = len(values)
    out = np.full(n, np.nan)

    warmup = min(rsi_lookback + stoch_lookback - 1, n)
    if warmup >= n:
        return out

    rsi_vals = _wilder_rsi(values, rsi_lookback)
    rsi_s = pd.Series(rsi_vals[rsi_lookback:])
    max_vals = rsi_s.rolling(stoch_lookback).max().to_numpy()[stoch_lookback - 1 :]
    min_vals = rsi_s.rolling(stoch_lookback).min().to_numpy()[stoch_lookback - 1 :]

    stoch = 100.0 * (rsi_vals[warmup:] - min_vals) / (max_vals - min_vals + 1e-60)
    if n_to_smooth > 1:
        stoch = _ema(stoch, 2.0 / (n_to_smooth + 1.0))

    out[warmup:] = stoch
    return out


def stochastic_rsi(
    close: pd.Series | np.ndarray,
    rsi_lookback: int = 14,
    stoch_lookback: int = 14,
    n_to_smooth: int = 10,
) -> pd.Series | np.ndarray:
    """
    Stochastic RSI: a stochastic oscillator applied to RSI rather than price.
    (COMP_VAR.CPP `VAR_STOCHASTIC_RSI`).

    Parameters
    ----------
    close : pd.Series or np.ndarray
        Close price series.
    rsi_lookback : int, default 14
        RSI lookback period.
    stoch_lookback : int, default 14
        Stochastic lookback window applied to the RSI series.
    n_to_smooth : int, default 10
        Final exponential smoothing period. 0 or 1 means no smoothing.

    Returns
    -------
    pd.Series or np.ndarray
        Stochastic RSI in [0, 100]. The first `rsi_lookback + stoch_lookback - 1`
        non-NaN bars are NaN. NaN bars in `close` are skipped, as in `rsi`.
    """
    if rsi_lookback < 2:
        raise ValueError(f"rsi_lookback must be >= 2, got {rsi_lookback}")
    if stoch_lookback < 2:
        raise ValueError(f"stoch_lookback must be >= 2, got {stoch_lookback}")

    values = np.asarray(close, dtype=float)
    pos = valid_positions(values)
    out = _stochastic_rsi(values[pos], rsi_lookback, stoch_lookback, n_to_smooth)
    return match_input(scatter_valid(out, pos, len(values)), close)


def ma_diff(
    close: pd.Series | np.ndarray,
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    short_length: int = 10,
    long_length: int = 100,
    lag: int = 10,
) -> pd.Series | np.ndarray:
    """
    Moving Average Difference: normalized difference between a short- and long-term
    moving average of close, with the long-term average optionally lagged. (COMP_VAR.CPP `VAR_MA_DIFF`).

    Parameters
    ----------
    close, high, low : pd.Series or np.ndarray
        Price series.
    short_length : int, default 10
        Lookback for the short-term moving average. Must be >= 1 and at most
        `long_length + lag`, so the short window never reaches before the
        first bar.
    long_length : int, default 100
        Lookback for the long-term moving average. Must be >= 1.
    lag : int, default 10
        Number of bars the long-term moving average is lagged behind the current bar.
        Often 0 or equal to `short_length`. Must be >= 0 (a negative lag would read
        future bars).

    Returns
    -------
    pd.Series or np.ndarray
        MA Difference in roughly [-50, 50]. The first `long_length + lag` values are
        NaN.
    """
    if short_length < 1:
        raise ValueError(f"short_length must be >= 1, got {short_length}")
    if long_length < 1:
        raise ValueError(f"long_length must be >= 1, got {long_length}")
    if lag < 0:
        raise ValueError(f"lag must be >= 0, got {lag}")
    if short_length > long_length + lag:
        raise ValueError(
            f"short_length must be <= long_length + lag, got {short_length} > "
            f"{long_length} + {lag}"
        )

    close_s = to_series(close)
    n = len(close_s)
    out = np.full(n, np.nan)

    warmup = min(long_length + lag, n)
    if warmup >= n:
        return match_input(out, close)

    atr_vals = atr_linear(high, low, close_s, long_length + lag).to_numpy()
    short_ma = close_s.rolling(short_length).mean().to_numpy()[warmup:]
    long_ma = close_s.rolling(long_length).mean().to_numpy()[warmup - lag : n - lag]

    center_diff = 0.5 * (long_length - 1.0) + lag - 0.5 * (short_length - 1.0)
    norm_factor = np.sqrt(abs(center_diff))
    denom = norm_factor * atr_vals[warmup:] + 1e-60
    out[warmup:] = 100.0 * ndtr(1.5 * (short_ma - long_ma) / denom) - 50.0

    return match_input(out, close)


def _check_ema_lengths(short_length: int, long_length: int, n_to_smooth: int) -> None:
    """Validate the EMA periods shared by `macd` and `ppo`."""
    # A period of 0 gives alpha = 2, an EMA that oscillates instead of smoothing.
    if short_length < 1:
        raise ValueError(f"short_length must be >= 1, got {short_length}")
    if long_length < 1:
        raise ValueError(f"long_length must be >= 1, got {long_length}")
    if n_to_smooth < 0:
        raise ValueError(f"n_to_smooth must be >= 0, got {n_to_smooth}")


def macd(
    close: pd.Series | np.ndarray,
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    short_length: int = 10,
    long_length: int = 100,
    n_to_smooth: int = 5,
) -> pd.Series | np.ndarray:
    """
    MACD (Moving Average Convergence Divergence): ATR-normalized difference between
    short- and long-term exponential moving averages of close, optionally
    differenced against its own exponential smoothing. (COMP_VAR.CPP `VAR_MACD`).

    Parameters
    ----------
    close, high, low : pd.Series or np.ndarray
        Price series.
    short_length : int, default 10
        Period of the short-term EMA. Must be >= 1.
    long_length : int, default 100
        Period of the long-term EMA. Must be >= 1.
    n_to_smooth : int, default 5
        Period of the final exponential smoothing used to compute the differenced
        output. 0 or 1 means no differencing. Must be >= 0.

    Returns
    -------
    pd.Series or np.ndarray
        MACD, roughly in [-100, 100] if differenced or [-50, 50] otherwise. The first
        `long_length + n_to_smooth` values are NaN.
    """
    _check_ema_lengths(short_length, long_length, n_to_smooth)
    c = np.asarray(close, dtype=float)
    n = len(c)

    warmup = min(long_length + n_to_smooth, n)
    if warmup >= n:
        return match_input(np.full(n, np.nan), close)

    tr = true_range(high, low, close).to_numpy(copy=True)  # copy: pandas>=3 views are read-only
    tr[0] = 0.0  # placeholder: no window with k <= idx ever includes index 0
    cum_tr = np.cumsum(tr)

    idx = np.arange(1, n)
    k = np.minimum(long_length + n_to_smooth, idx)
    atr_vals = (cum_tr[idx] - cum_tr[idx - k]) / k

    long_ema = _ema(c, 2.0 / (long_length + 1.0))
    short_ema = _ema(c, 2.0 / (short_length + 1.0))

    center_diff = 0.5 * (long_length - 1.0) - 0.5 * (short_length - 1.0)
    norm_factor = np.sqrt(abs(center_diff))

    out = np.zeros(n)
    denom = norm_factor * atr_vals + 1e-15
    out[1:] = 100.0 * ndtr((short_ema[1:] - long_ema[1:]) / denom) - 50.0

    if n_to_smooth > 1:
        smoothed = _ema(out, 2.0 / (n_to_smooth + 1.0))
        out[1:] -= smoothed[1:]

    out[:warmup] = np.nan
    return match_input(out, close)


def ppo(
    close: pd.Series | np.ndarray,
    short_length: int = 10,
    long_length: int = 100,
    n_to_smooth: int = 5,
) -> pd.Series | np.ndarray:
    """
    PPO (Percentage Price Oscillator): percentage difference between short- and
    long-term exponential moving averages of close, optionally differenced against
    its own exponential smoothing. (COMP_VAR.CPP `VAR_PPO`).

    Parameters
    ----------
    close : pd.Series or np.ndarray
        Close price series.
    short_length : int, default 10
        Period of the short-term EMA. Must be >= 1.
    long_length : int, default 100
        Period of the long-term EMA. Must be >= 1.
    n_to_smooth : int, default 5
        Period of the final exponential smoothing used to compute the differenced
        output. 0 or 1 means no differencing. Must be >= 0.

    Returns
    -------
    pd.Series or np.ndarray
        PPO, roughly in [-100, 100] if differenced or [-50, 50] otherwise. The first
        `long_length + n_to_smooth` values are NaN.
    """
    _check_ema_lengths(short_length, long_length, n_to_smooth)
    c = np.asarray(close, dtype=float)
    n = len(c)

    warmup = min(long_length + n_to_smooth, n)
    if warmup >= n:
        return match_input(np.full(n, np.nan), close)

    long_ema = _ema(c, 2.0 / (long_length + 1.0))
    short_ema = _ema(c, 2.0 / (short_length + 1.0))

    out = np.zeros(n)
    raw = 100.0 * (short_ema[1:] - long_ema[1:]) / (long_ema[1:] + 1e-15)
    out[1:] = 100.0 * ndtr(0.2 * raw) - 50.0

    if n_to_smooth > 1:
        smoothed = _ema(out, 2.0 / (n_to_smooth + 1.0))
        out[1:] -= smoothed[1:]

    out[:warmup] = np.nan
    return match_input(out, close)


def adx(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    lookback: int = 14,
) -> pd.Series | np.ndarray:
    """
    ADX (Average Directional Movement Index), Wilder's original two-stage
    initialization followed by exponential smoothing. (COMP_VAR.CPP `VAR_ADX`).

    Parameters
    ----------
    high, low, close : pd.Series or np.ndarray
        Price series.
    lookback : int, default 14
        Wilder smoothing period.

    Returns
    -------
    pd.Series or np.ndarray
        ADX in roughly [0, 100]. The first `2 * lookback - 1` values are NaN.
    """
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")

    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    out = np.full(n, np.nan)

    warmup = min(2 * lookback - 1, n)
    if warmup >= n:
        return match_input(out, close)

    dm_plus_raw = np.diff(h)
    dm_minus_raw = -np.diff(l)
    up_wins = dm_plus_raw >= dm_minus_raw
    dm_plus = np.where(up_wins, np.maximum(dm_plus_raw, 0.0), 0.0)
    dm_minus = np.where(up_wins, 0.0, np.maximum(dm_minus_raw, 0.0))
    tr = np.maximum.reduce([h[1:] - l[1:], h[1:] - c[:-1], c[:-1] - l[1:]])

    # Primary initialization: sum over the first `lookback` bar-to-bar moves.
    init_p = dm_plus[:lookback].sum()
    init_m = dm_minus[:lookback].sum()
    init_tr = tr[:lookback].sum()

    # Wilder-smoothed DM+, DM-, and TR from bar `lookback` onward.
    decay = (lookback - 1.0) / lookback
    if len(tr) > lookback:
        rest_p, _ = lfilter([1.0], [1.0, -decay], dm_plus[lookback:], zi=np.array([decay * init_p]))
        rest_m, _ = lfilter([1.0], [1.0, -decay], dm_minus[lookback:], zi=np.array([decay * init_m]))
        rest_tr, _ = lfilter([1.0], [1.0, -decay], tr[lookback:], zi=np.array([decay * init_tr]))
        dms_plus = np.concatenate(([init_p], rest_p))
        dms_minus = np.concatenate(([init_m], rest_m))
        atr_vals = np.concatenate(([init_tr], rest_tr))
    else:
        dms_plus = np.array([init_p])
        dms_minus = np.array([init_m])
        atr_vals = np.array([init_tr])

    di_plus = dms_plus / (atr_vals + 1e-10)
    di_minus = dms_minus / (atr_vals + 1e-10)
    dx = np.abs(di_plus - di_minus) / (di_plus + di_minus + 1e-10)

    # Secondary initialization averages the first `lookback` DX values, then Wilder EMA.
    adx_init = dx[:lookback].mean()
    out[warmup] = 100.0 * adx_init
    if len(dx) > lookback:
        alpha = 1.0 / lookback
        adx_rest, _ = lfilter([alpha], [1.0, -decay], dx[lookback:], zi=np.array([decay * adx_init]))
        out[warmup + 1 :] = 100.0 * adx_rest

    return match_input(out, close)


def aroon(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    kind: str = "up",
    lookback: int = 100,
) -> pd.Series | np.ndarray:
    """
    Aroon Up/Down/Diff. (COMP_VAR.CPP `VAR_AROON_UP` / `VAR_AROON_DOWN` / `VAR_AROON_DIFF`).

    Parameters
    ----------
    high, low : pd.Series or np.ndarray
        Price series.
    kind : {"up", "down", "diff"}, default "up"
        Which Aroon variant to compute.
    lookback : int, default 100
        Lookback window (the indicator examines `lookback + 1` bars including the
        current one).

    Returns
    -------
    pd.Series or np.ndarray
        Aroon Up/Down in [0, 100], or Aroon Diff in [-100, 100]. The first `lookback`
        values are NaN.
    """
    if kind not in ("up", "down", "diff"):
        raise ValueError(f"kind must be one of 'up', 'down', 'diff', got {kind!r}")
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")

    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    n = len(h)
    out = np.full(n, np.nan)

    warmup = min(lookback, n)
    if warmup >= n:
        return match_input(out, high)

    up = down = 0.0
    if kind in ("up", "diff"):
        offset_max = np.argmax(sliding_window_view(h, lookback + 1)[:, ::-1], axis=1)
        up = 100.0 * (lookback - offset_max) / lookback
    if kind in ("down", "diff"):
        offset_min = np.argmin(sliding_window_view(l, lookback + 1)[:, ::-1], axis=1)
        down = 100.0 * (lookback - offset_min) / lookback

    out[warmup:] = up if kind == "up" else down if kind == "down" else up - down
    return match_input(out, high)
