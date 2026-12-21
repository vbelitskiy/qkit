import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import ndtr
from scipy.stats import f

from qkit.utils.atr import atr_log, true_range
from qkit.utils.wrap import match_input, to_series


def _wilder_atr(high: np.ndarray, low: np.ndarray, tr: np.ndarray, period: int) -> np.ndarray:
    """Wilder-smoothed ATR core, NaN before index `period - 1`."""
    n = len(tr)
    out = np.full(n, np.nan)
    if n < period:
        return out

    seed = ((high[0] - low[0]) + tr[1:period].sum()) / period
    out[period - 1] = seed
    if n > period:
        alpha = 1.0 / period
        decay = (period - 1.0) / period
        out[period:], _ = lfilter([alpha], [1.0, -decay], tr[period:], zi=np.array([decay * seed]))

    return out


def atr(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    period: int = 14,
) -> pd.Series | np.ndarray:
    """
    Average True Range, Wilder-smoothed
    The seed value (at index `period - 1`) is a simple average of the
    first `period` true ranges, with bar 0's true range taken as high-low since it
    has no prior close. Each later value is `atr[i] = atr[i-1] + (tr[i] -
    atr[i-1]) / period`.

    Parameters
    ----------
    high, low, close : pd.Series or np.ndarray
        High, low, and close price series.
    period : int, default 14
        Smoothing period. Must be >= 1.

    Returns
    -------
    pd.Series or np.ndarray
        ATR series. The first `period - 1` values are NaN.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    high_s = to_series(high)
    low_s = to_series(low)
    tr = true_range(high_s, low_s, close).to_numpy()
    out = _wilder_atr(high_s.to_numpy(), low_s.to_numpy(), tr, period)
    return match_input(out, high)


def price_change_oscillator(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    short_length: int = 10,
    mult: int = 10,
) -> pd.Series | np.ndarray:
    """
    Price Change Oscillator: difference between the short- and long-window means of
    |log return|, normalized by the ATR over the long window and an ad hoc scaling
    constant, then compressed through the normal CDF. (COMP_VAR.CPP `VAR_PRICE_CHANGE_OSCILLATOR`).

    Parameters
    ----------
    high, low, close : pd.Series or np.ndarray
        Price series.
    short_length : int, default 10
        Short-term lookback for the mean |log return|. Must be >= 1.
    mult : int, default 10
        Long-term lookback is `short_length * mult`. Must be >= 2.

    Returns
    -------
    pd.Series or np.ndarray
        PCO in roughly [-50, 50]. The first `short_length * mult` values are NaN.
    """
    if short_length < 1:
        raise ValueError(f"short_length must be >= 1, got {short_length}")
    if mult < 2:
        raise ValueError(f"mult must be >= 2, got {mult}")

    close_s = to_series(close)
    long_length = short_length * mult

    abs_log_ret = np.log(close_s).diff().abs()

    short_mean = abs_log_ret.rolling(short_length).mean()
    long_mean = abs_log_ret.rolling(long_length).mean()

    c = 0.36 + 1.0 / short_length + 0.7 * np.log(0.5 * mult) / 1.609
    denom = c * atr_log(high, low, close_s, long_length)

    raw = ((short_mean - long_mean) / denom).to_numpy()
    out = 100.0 * ndtr(4.0 * raw) - 50.0
    return match_input(out, close)


def variance_ratio(
    close: pd.Series | np.ndarray,
    kind: str = "price",
    short_length: int = 10,
    mult: int = 10,
) -> pd.Series | np.ndarray:
    """
    Price/Change Variance Ratio: ratio of the (population) variance of log price (or
    of close-to-close log changes) over a short window to the same quantity over a
    long window, compressed through the F-distribution CDF.
    (COMP_VAR.CPP `VAR_PRICE_VARIANCE_RATIO` / `VAR_CHANGE_VARIANCE_RATIO`).

    Parameters
    ----------
    close : pd.Series or np.ndarray
        Close price series.
    kind : {"price", "change"}, default "price"
        "price" computes the ratio on `log(close)` itself (Price Variance Ratio);
        "change" computes it on `diff(log(close))` (Change Variance Ratio).
    short_length : int, default 10
        Short-term lookback. Must be >= 2: the variance of a single value is 0,
        which makes the output a constant -50.
    mult : int, default 10
        Long-term lookback is `short_length * mult`. Must be >= 2.

    Returns
    -------
    pd.Series or np.ndarray
        Variance ratio in roughly [-50, 50]. The first `short_length * mult - 1`
        ("price") or `short_length * mult` ("change") values are NaN.
    """
    if kind not in ("price", "change"):
        raise ValueError(f"kind must be one of 'price', 'change', got {kind!r}")
    if short_length < 2:
        raise ValueError(f"short_length must be >= 2, got {short_length}")
    if mult < 2:
        raise ValueError(f"mult must be >= 2, got {mult}")

    close_s = to_series(close)
    long_length = short_length * mult

    log_close = pd.Series(np.log(close_s.to_numpy()), index=close_s.index)
    series = log_close.diff() if kind == "change" else log_close

    short_var = series.rolling(short_length).var(ddof=0)
    long_var = series.rolling(long_length).var(ddof=0)

    ratio = (short_var / long_var).where(long_var != 0, 1.0)

    if kind == "change":
        out = 100.0 * f.cdf(ratio, 4, 4 * mult) - 50.0
    else:
        out = 100.0 * f.cdf(mult * ratio, 2, 2 * mult) - 50.0
    return match_input(out, close)
