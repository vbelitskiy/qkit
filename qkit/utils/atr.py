import numpy as np
import pandas as pd

from qkit.utils.wrap import to_series


def atr_log(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    window: int,
) -> pd.Series:
    """
    Rolling mean of the log-domain true range. (COMP_VAR.CPP `atr`, called
    with `use_log=1`), used to normalize Trend and CMMA by recent volatility.

    Parameters
    ----------
    high, low, close : pd.Series or np.ndarray
        High, low, and close price series.
    window : int
        Number of bars to average over.

    Returns
    -------
    pd.Series
        Rolling mean of `log(max(high/low, high/prev_close, prev_close/low))`.
        The first `window` values are `NaN` (requires `window + 1` price bars: the
        window itself plus one prior close).
    """
    high_s = to_series(high)
    h = high_s.to_numpy(dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(h)

    log_tr = np.full(n, np.nan)
    if n > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.maximum.reduce([h[1:] / l[1:], h[1:] / c[:-1], c[:-1] / l[1:]])
            log_tr[1:] = np.log(ratios)
    return pd.Series(log_tr, index=high_s.index).rolling(window).mean()


def true_range(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
) -> pd.Series:
    """
    Linear-domain true range, `max(high-low, high-prev_close, prev_close-low)` per
    bar. (COMP_VAR.CPP `atr`, the per-bar `term` with `use_log=0`).

    Parameters
    ----------
    high, low, close : pd.Series or np.ndarray
        High, low, and close price series.

    Returns
    -------
    pd.Series
        True range per bar. The first value is `NaN` (no prior close).
    """
    high_s = to_series(high)
    h = high_s.to_numpy(dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(h)

    tr = np.full(n, np.nan)
    if n > 1:
        tr[1:] = np.maximum.reduce([h[1:] - l[1:], h[1:] - c[:-1], c[:-1] - l[1:]])
    return pd.Series(tr, index=high_s.index)


def atr_linear(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    window: int,
) -> pd.Series:
    """
    Rolling mean of the linear-domain true range. (COMP_VAR.CPP `atr`,
    called with `use_log=0`), used to normalize MA Difference.

    Parameters
    ----------
    high, low, close : pd.Series or np.ndarray
        High, low, and close price series.
    window : int
        Number of bars to average over.

    Returns
    -------
    pd.Series
        Rolling mean of `true_range`. The first `window` values are `NaN` (requires
        `window + 1` price bars: the window itself plus one prior close).
    """
    return true_range(high, low, close).rolling(window).mean()
