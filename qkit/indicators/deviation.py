import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import ndtr

from qkit.utils.atr import atr_log
from qkit.utils.legendre import legendre_3
from qkit.utils.wrap import match_input, to_series

_DEVIATION_DEGREE = {"linear": 1, "quadratic": 2, "cubic": 3}
# RMS residual below this fraction of the window's largest |log-price| is rounding noise.
_EXACT_FIT_RTOL = 1e-12
_CHUNK_ELEMS = 1 << 19  # ~4 MiB of float64 per window chunk


def cmma(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    price_lookback: int = 10,
    atr_lookback: int = 252,
) -> pd.Series | np.ndarray:
    """
    Close Minus Moving Average: deviation of the current log-close from the mean of
    the preceding `price_lookback` log-closes, normalized by ATR and compressed
    through the normal CDF. (COMP_VAR.CPP `VAR_CLOSE_MINUS_MA`).

    Parameters
    ----------
    high, low, close : pd.Series or np.ndarray
        Price series.
    price_lookback : int, default 10
        Number of preceding closes (excluding the current bar) averaged for the MA.
    atr_lookback : int, default 252
        Window for the ATR used to normalize the deviation.

    Returns
    -------
    pd.Series or np.ndarray
        CMMA in roughly [-50, 50]. The first `max(price_lookback, atr_lookback)`
        values are NaN.
    """
    close_s = to_series(close)
    log_close = np.log(close_s)

    ma = log_close.rolling(price_lookback).mean().shift(1)
    denom = atr_log(high, low, close_s, atr_lookback) * np.sqrt(price_lookback + 1)

    out = 100.0 * ndtr(((log_close - ma) / denom).to_numpy()) - 50.0
    return match_input(out, close)


def deviation(
    close: pd.Series | np.ndarray,
    kind: str = "linear",
    lookback: int = 20,
) -> pd.Series | np.ndarray:
    """
    Linear/Quadratic/Cubic Deviation: deviation of the current log-close from the
    value predicted for it by a least-squares Legendre-polynomial fit (up to the
    given degree, plus a constant) over the lookback window, scaled by the fit's RMS
    residual. (COMP_VAR.CPP `VAR_LINEAR/QUADRATIC/CUBIC_DEVIATION`).

    Parameters
    ----------
    close : pd.Series or np.ndarray
        Close price series.
    kind : {"linear", "quadratic", "cubic"}, default "linear"
        Highest degree of the fitted polynomial (always includes a constant term and
        all lower degrees).
    lookback : int, default 20
        Regression window. Must be >= 3 (linear), >= 4 (quadratic), or >= 5 (cubic) —
        fewer points than fit parameters + 1 gives a degenerate zero-residual fit.

    Returns
    -------
    pd.Series or np.ndarray
        Deviation in roughly [-50, 50]. The first `lookback - 1` values are NaN.
    """
    degree = _DEVIATION_DEGREE.get(kind)
    if degree is None:
        raise ValueError(f"kind must be one of {sorted(_DEVIATION_DEGREE)}, got {kind!r}")
    min_lookback = degree + 2
    if lookback < min_lookback:
        raise ValueError(f"lookback must be >= {min_lookback} for kind={kind!r}, got {lookback}")

    close_s = to_series(close)
    n = len(close_s)
    out = np.full(n, np.nan)

    warmup = min(lookback - 1, n)
    if warmup >= n:
        return match_input(out, close)

    log_close = np.log(close_s.to_numpy())
    basis = np.column_stack(legendre_3(lookback)[:degree])

    windows = sliding_window_view(log_close, lookback)
    rows = n - warmup
    chunk = max(1, _CHUNK_ELEMS // lookback)
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        w = windows[start:stop]

        centered = w - w.mean(axis=1, keepdims=True)
        resid = centered - (centered @ basis) @ basis.T
        rms = np.sqrt(np.mean(resid * resid, axis=1))

        # An exactly-fitted window leaves only floating-point noise (~1e-17) in the
        # residuals; dividing by that would amplify it into a spurious large value.
        # Treat an RMS residual at rounding-error level as zero -> neutral output 0.
        exact_fit = rms <= _EXACT_FIT_RTOL * np.abs(w).max(axis=1)
        safe_rms = np.where(exact_fit, 1.0, rms)
        vals = 100.0 * ndtr(0.6 * resid[:, -1] / safe_rms) - 50.0
        out[warmup + start : warmup + stop] = np.where(exact_fit, 0.0, vals)

    return match_input(out, close)
