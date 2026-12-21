"""
Cross-sectional multi-market indicators.
(COMP_VAR.CPP in the Mult directory).

Input convention: these indicators accept pd.DataFrame with markets as columns
— a deliberate exception to the Series/ndarray-only input convention used elsewhere
in qkit, since cross-sectional computation over a universe inherently requires 2D
input.
"""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import f as fdist

from qkit.indicators.deviation import cmma
from qkit.indicators.trend import trend
from qkit.utils.smooth import ema as _ema

_VALID_BASIS = {"trend", "cmma"}
_CHUNK_ELEMS = 1 << 19  # ~4 MiB of float64 per window chunk


def _chunk_rows(window: int, n_markets: int) -> int:
    """Number of rolling windows to process per batch within the memory budget."""
    return max(1, _CHUNK_ELEMS // max(window * n_markets, 1))


def _compute_basis(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    basis: str,
    lookback: int,
    atr_length: int,
) -> pd.DataFrame:
    """Compute a basis indicator (trend or CMMA) for every market (column)."""
    if basis not in _VALID_BASIS:
        raise ValueError(f"basis must be one of {sorted(_VALID_BASIS)}, got {basis!r}")

    result = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for col in close.columns:
        if basis == "trend":
            result[col] = trend(
                close[col], high[col], low[col],
                kind="linear", lookback=lookback, atr_length=atr_length,
            )
        else:
            result[col] = cmma(
                high[col], low[col], close[col],
                price_lookback=lookback, atr_lookback=atr_length,
            )
    return result


def cross_rank(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    basis: str = "trend",
    market: int | str = 0,
    lookback: int = 20,
    atr_length: int = 252,
) -> pd.Series:
    """
    Percentile rank of one market's basis indicator within the universe, minus 50.
    (COMP_VAR.CPP `VAR_TREND_RANK` / `VAR_CMMA_RANK`).

    Parameters
    ----------
    close, high, low : pd.DataFrame
        OHLC DataFrames with markets as columns (same columns/index).
    basis : {"trend", "cmma"}, default "trend"
        Which single-market indicator to rank.
    market : int or str, default 0
        Column index (int) or column name (str) of the market to rank.
    lookback : int, default 20
    atr_length : int, default 252

    Returns
    -------
    pd.Series
        Percentile rank minus 50, in [-50, 50].
    """
    indicators = _compute_basis(close, high, low, basis, lookback, atr_length)

    if isinstance(market, int):
        market_col = indicators.columns[market]
    else:
        market_col = market

    n_markets = len(indicators.columns)
    if n_markets < 2:
        raise ValueError(f"cross_rank needs at least 2 markets, got {n_markets}")
    pctile = (indicators.rank(method="min", axis=1) - 1) / (n_markets - 1)
    return pctile[market_col] * 100.0 - 50.0


def cross_median(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    basis: str = "trend",
    lookback: int = 20,
    atr_length: int = 252,
) -> pd.Series:
    """
    Median of a basis indicator across the universe of markets.
    (COMP_VAR.CPP `VAR_TREND_MEDIAN` / `VAR_CMMA_MEDIAN`).
    """
    indicators = _compute_basis(close, high, low, basis, lookback, atr_length)
    return indicators.median(axis=1)


def cross_range(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    basis: str = "trend",
    lookback: int = 20,
    atr_length: int = 252,
) -> pd.Series:
    """
    Range (max - min) of a basis indicator across the universe.
    (COMP_VAR.CPP `VAR_TREND_RANGE` / `VAR_CMMA_RANGE`).
    """
    indicators = _compute_basis(close, high, low, basis, lookback, atr_length)
    return indicators.max(axis=1) - indicators.min(axis=1)


def cross_iqr(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    basis: str = "trend",
    lookback: int = 20,
    atr_length: int = 252,
) -> pd.Series:
    """
    Interquartile range of a basis indicator across the universe.
    (COMP_VAR.CPP `VAR_TREND_IQR` / `VAR_CMMA_IQR`).
    """
    indicators = _compute_basis(close, high, low, basis, lookback, atr_length)
    q75 = indicators.quantile(0.75, axis=1)
    q25 = indicators.quantile(0.25, axis=1)
    return q75 - q25


def clump(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    basis: str = "trend",
    lookback: int = 20,
    atr_length: int = 252,
) -> pd.Series:
    """
    CLUMP60: measures clumping of the basis indicator at extremes.
    (COMP_VAR.CPP `VAR_TREND_CLUMP` / `VAR_CMMA_CLUMP`).

    If the 40th percentile > 0 (at least 60% of markets are positive),
    return it. If the 60th percentile < 0 (at least 60% are negative),
    return it. Otherwise 0. NaN during the basis indicator's warm-up.
    """
    indicators = _compute_basis(close, high, low, basis, lookback, atr_length)
    p40 = indicators.quantile(0.40, axis=1)
    p60 = indicators.quantile(0.60, axis=1)
    out = pd.Series(0.0, index=close.index)
    out = out.where(~(p40 > 0), p40)
    out = out.where(~(p60 < 0), p60)
    return out.mask(p40.isna())


def mahalanobis(
    close: pd.DataFrame,
    lookback: int = 252,
    smooth_length: int = 0,
) -> pd.Series:
    """
    Mahalanobis distance indicator: detects bars where the cross-sectional
    vector of log-returns is anomalous relative to the recent covariance.
    (COMP_VAR.CPP `VAR_MAHAL`).

    Parameters
    ----------
    close : pd.DataFrame
        Close prices with markets as columns.
    lookback : int, default 252
        Covariance window (excludes the current bar). Must be at least the
        number of markets + 2: the F statistic needs `lookback - 1 - markets`
        degrees of freedom, and with none the output would be 0 on every bar.
    smooth_length : int, default 0
        EMA smoothing period. 0 or 1 for no smoothing.

    Returns
    -------
    pd.Series
        Mahalanobis indicator (>= 0). The first `lookback + 1` values are NaN.
    """
    m = close.shape[1]
    if lookback < m + 2:
        raise ValueError(f"lookback must be >= markets + 2 = {m + 2}, got {lookback}")

    log_prices = np.log(close.to_numpy(dtype=float))
    n = log_prices.shape[0]
    log_returns = np.diff(log_prices, axis=0)
    n_ret = log_returns.shape[0]

    warmup = min(lookback, n_ret)
    out = np.full(n_ret, np.nan)
    if warmup < n_ret:
        # Windows exclude the current bar: row r covers log_returns[r : r + lookback].
        windows = sliding_window_view(log_returns[:-1], lookback, axis=0)
        rows = n_ret - warmup
        k = lookback - 1 - m
        f_scale = (lookback - 1.0) * k / (m * lookback * (lookback - 2.0))
        chunk = _chunk_rows(lookback, m)

        for start in range(0, rows, chunk):
            stop = min(start + chunk, rows)
            w = windows[start:stop]  # (batch, m, lookback)
            means = w.mean(axis=2)
            centered = w - means[:, :, None]
            covs = np.matmul(centered, centered.swapaxes(1, 2)) / (lookback - 1)
            x = log_returns[warmup + start : warmup + stop] - means

            singular = np.zeros(stop - start, dtype=bool)
            try:
                sol = np.linalg.solve(covs, x[..., None])[..., 0]
                d2 = np.einsum("ij,ij->i", x, sol)
            except np.linalg.LinAlgError:
                d2 = np.zeros(stop - start)
                for i in range(stop - start):
                    try:
                        sol_i = np.linalg.solve(covs[i], x[i])
                        d2[i] = float(x[i] @ sol_i)
                    except np.linalg.LinAlgError:
                        singular[i] = True

            cdf = np.clip(fdist.cdf(f_scale * d2, m, k), 0.5, 0.99999)
            vals = np.log(cdf / (1.0 - cdf))
            if singular.any():
                vals[singular] = 0.0
            out[warmup + start : warmup + stop] = vals

        if smooth_length > 1:
            alpha = 2.0 / (smooth_length + 1.0)
            valid = out[warmup:]
            if np.isnan(valid).any():
                for i in range(1, len(valid)):
                    if not (np.isnan(valid[i]) or np.isnan(valid[i - 1])):
                        valid[i] = alpha * valid[i] + (1.0 - alpha) * valid[i - 1]
            else:
                out[warmup:] = _ema(valid, alpha)

    result = np.full(n, np.nan)
    result[1:] = out
    return pd.Series(result, index=close.index)


def _batched_return_cov(
    windows: np.ndarray,
    diag_idx: np.ndarray,
) -> np.ndarray:
    """Population covariance matrices for a batch of return windows (batch, m, win_ret),
    with a 1e-60 diagonal floor matching `_log_return_cov`."""
    win_ret = windows.shape[2]
    centered = windows - windows.mean(axis=2, keepdims=True)
    covs = np.matmul(centered, centered.swapaxes(1, 2)) / win_ret
    covs[:, diag_idx, diag_idx] += 1e-60
    return covs


def absorption_ratio(
    close: pd.DataFrame,
    lookback: int = 252,
    fraction: float = 0.2,
) -> pd.Series:
    """
    Absorption ratio: fraction of total variance explained by the dominant
    eigenvalues of the covariance matrix.
    (COMP_VAR.CPP `VAR_ABS_RATIO`).

    Parameters
    ----------
    close : pd.DataFrame
        Close prices with markets as columns.
    lookback : int, default 252
        Covariance window (includes the current bar). Must be >= k + 3, where
        k is the number of retained eigenvalues: the window's `lookback - 1`
        returns give at most `lookback - 2` non-zero eigenvalues, and with no
        more than k of them the ratio is 100 on every bar.
    fraction : float, default 0.2
        Fraction of eigenvalues to retain, k = max(round(fraction * markets), 1).

    Returns
    -------
    pd.Series
        Absorption ratio * 100 (EMA-smoothed). The first `lookback - 1`
        values are NaN.
    """
    m = close.shape[1]
    k = max(int(fraction * m + 0.5), 1)
    if lookback < k + 3:
        raise ValueError(
            f"lookback must be >= k + 3 = {k + 3} ({k} retained eigenvalues), got {lookback}"
        )

    log_prices = np.log(close.to_numpy(dtype=float))
    n = log_prices.shape[0]
    warmup = min(lookback - 1, n)
    out = np.full(n, np.nan)
    if warmup >= n:
        return pd.Series(out, index=close.index)

    win_ret = lookback - 1
    log_returns = np.diff(log_prices, axis=0)
    windows = sliding_window_view(log_returns, win_ret, axis=0)
    rows = n - warmup

    top_sums = np.empty(rows, dtype=float)
    totals = np.empty(rows, dtype=float)
    diag_idx = np.arange(m)
    chunk = _chunk_rows(win_ret, m)

    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        covs = _batched_return_cov(windows[start:stop], diag_idx)
        evals = np.linalg.eigvalsh(covs)  # ascending along last axis
        top_sums[start:stop] = evals[:, -k:].sum(axis=1)
        totals[start:stop] = evals.sum(axis=1)

    alpha = 2.0 / (lookback / 2.0 + 1.0)
    smoothed_numer = _ema(top_sums, alpha)
    smoothed_denom = _ema(totals, alpha)
    out[warmup:] = 100.0 * smoothed_numer / (smoothed_denom + 1e-30)
    return pd.Series(out, index=close.index)


def absorption_shift(
    close: pd.DataFrame,
    lookback: int = 252,
    fraction: float = 0.2,
    long_lookback: int = 252,
    short_lookback: int = 10,
) -> pd.Series:
    """
    Absorption shift: standardized difference between short- and long-term
    moving averages of the absorption ratio.
    (COMP_VAR.CPP `VAR_ABS_SHIFT`).

    Parameters
    ----------
    close : pd.DataFrame
        Close prices with markets as columns.
    lookback : int, default 252
        Covariance window for absorption ratio.
    fraction : float, default 0.2
        Fraction of eigenvalues to retain.
    long_lookback : int, default 252
        Long-term MA window for the shift.
    short_lookback : int, default 10
        Short-term MA window for the shift.

    Returns
    -------
    pd.Series
        Absorption shift. The first `lookback - 1 + long_lookback - 1`
        values are NaN.
    """
    if not 1 <= short_lookback < long_lookback:
        raise ValueError(
            "need 1 <= short_lookback < long_lookback, got "
            f"short_lookback={short_lookback}, long_lookback={long_lookback}"
        )

    ar = absorption_ratio(close, lookback=lookback, fraction=fraction)
    n = len(ar)
    warmup = min(lookback - 1 + long_lookback - 1, n)
    out = np.full(n, np.nan)
    if warmup >= n:
        return pd.Series(out, index=close.index)

    short_mean = ar.rolling(short_lookback).mean().to_numpy()[warmup:]
    long_mean = ar.rolling(long_lookback).mean().to_numpy()[warmup:]
    long_std = ar.rolling(long_lookback).std(ddof=0).to_numpy()[warmup:]

    pos = long_std > 0.0
    out[warmup:] = np.where(
        pos,
        (short_mean - long_mean) / np.where(pos, long_std, 1.0),
        0.0,
    )
    return pd.Series(out, index=close.index)


def coherence(
    close: pd.DataFrame,
    lookback: int = 252,
    lag: int = 0,
) -> pd.Series:
    """
    Coherence: weighted imbalance of eigenvalues of the correlation matrix,
    measuring the degree to which markets move synchronously.
    (COMP_VAR.CPP `VAR_COHERENCE` / `VAR_DELTA_COHERENCE`).

    Parameters
    ----------
    close : pd.DataFrame
        Close prices with markets as columns.
    lookback : int, default 252
        Covariance/correlation window (includes the current bar). Must be
        >= 4: with 2 returns or fewer every correlation is +1 or -1 and the
        output is constant.
    lag : int, default 0
        If > 0, compute delta coherence (difference over `lag` bars).

    Returns
    -------
    pd.Series
        Coherence in roughly [-100, 100]. The first `lookback - 1` (+ lag)
        values are NaN.
    """
    log_prices = np.log(close.to_numpy(dtype=float))
    n, m = log_prices.shape
    if m < 2:
        raise ValueError(f"coherence needs at least 2 markets, got {m}")
    if lookback < 4:
        raise ValueError(f"lookback must be >= 4, got {lookback}")

    warmup = min(lookback - 1, n)
    out = np.full(n, np.nan)
    if warmup >= n:
        return pd.Series(out, index=close.index)

    factor = 0.5 * (m - 1)
    weights = (factor - np.arange(m)) / factor

    win_ret = lookback - 1
    log_returns = np.diff(log_prices, axis=0)
    windows = sliding_window_view(log_returns, win_ret, axis=0)
    rows = n - warmup
    diag_idx = np.arange(m)
    chunk = _chunk_rows(win_ret, m)

    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        covs = _batched_return_cov(windows[start:stop], diag_idx)
        stds = np.sqrt(np.diagonal(covs, axis1=1, axis2=2))
        outer = stds[:, :, None] * stds[:, None, :]
        outer = np.where(outer == 0.0, 1e-60, outer)
        corrs = covs / outer
        corrs[:, diag_idx, diag_idx] = 1.0

        evals = np.linalg.eigvalsh(corrs)[:, ::-1]
        weighted = evals @ weights
        total = evals.sum(axis=1)
        out[warmup + start : warmup + stop] = 200.0 * (weighted / total - 0.5)

    if lag > 0:
        warmup_total = min(warmup + lag, n)
        out_diff = np.full(n, np.nan)
        if warmup_total < n:
            out_diff[warmup_total:] = out[warmup_total:] - out[warmup_total - lag : n - lag]
        out = out_diff

    return pd.Series(out, index=close.index)
