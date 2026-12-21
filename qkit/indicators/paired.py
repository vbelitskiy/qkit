import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter
from scipy.stats import norm, rankdata

from qkit.indicators.deviation import cmma
from qkit.indicators.trend import trend
from qkit.utils.legendre import legendre_3
from qkit.utils.wrap import match_input, to_series


def _ema_skip_nan(values: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average starting at the first valid value, preserving NaNs."""
    out = values.copy()
    valid = ~np.isnan(out)
    if not np.any(valid):
        return out
    compact = out[valid]
    if len(compact) > 1:
        zi = np.array([compact[0] * (1.0 - alpha)], dtype=float)
        smoothed, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], compact, zi=zi)
        out[valid] = smoothed
    return out


def correlation(
    close1: pd.Series | np.ndarray,
    close2: pd.Series | np.ndarray,
    lookback: int = 63,
) -> pd.Series | np.ndarray:
    """
    Rolling Spearman rank correlation between two markets, scaled to [-50, 50].
    (COMP_VAR.CPP `VAR_CORRELATION`).

    Parameters
    ----------
    close1, close2 : pd.Series or np.ndarray
        Close prices for the two markets.
    lookback : int, default 63
        Rolling window for the correlation. Must be >= 3: a rank correlation
        of 2 points is always +1 or -1.

    Returns
    -------
    pd.Series or np.ndarray
        Correlation * 50, in roughly [-50, 50]. The first `lookback - 1`
        values are NaN.
    """
    if lookback < 3:
        raise ValueError(f"lookback must be >= 3, got {lookback}")
    c1 = to_series(close1).to_numpy(dtype=float)
    c2 = to_series(close2).to_numpy(dtype=float)
    n = len(c1)
    warmup = min(lookback - 1, n)

    out = np.full(n, np.nan)
    if n <= warmup:
        return match_input(out, close1)

    w1 = sliding_window_view(c1, lookback)
    w2 = sliding_window_view(c2, lookback)

    r1 = rankdata(w1, axis=1)
    r2 = rankdata(w2, axis=1)
    r1 -= r1.mean(axis=1, keepdims=True)
    r2 -= r2.mean(axis=1, keepdims=True)

    num = np.einsum("ij,ij->i", r1, r2)
    denom = np.sqrt(np.einsum("ij,ij->i", r1, r1) * np.einsum("ij,ij->i", r2, r2))
    has_nan = np.isnan(w1).any(axis=1) | np.isnan(w2).any(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where((denom > 0.0) & ~has_nan, num / denom, np.nan)
    out[warmup:] = 50.0 * np.clip(rho, -1.0, 1.0)
    return match_input(out, close1)


def delta_correlation(
    close1: pd.Series | np.ndarray,
    close2: pd.Series | np.ndarray,
    lookback: int = 63,
    lag: int = 63,
) -> pd.Series | np.ndarray:
    """
    Change in rolling Spearman correlation over `lag` bars.
    (COMP_VAR.CPP `VAR_DELTA_CORRELATION`).

    Parameters
    ----------
    close1, close2 : pd.Series or np.ndarray
        Close prices for the two markets.
    lookback : int, default 63
        Rolling window for the underlying correlation.
    lag : int, default 63
        Number of bars over which to difference the correlation.

    Returns
    -------
    pd.Series or np.ndarray
        Delta correlation in roughly [-100, 100]. The first
        `lookback - 1 + lag` values are NaN.
    """
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")

    corr = correlation(close1, close2, lookback)
    corr_np = corr if isinstance(corr, np.ndarray) else corr.to_numpy()

    n = len(corr_np)
    warmup = min(lookback - 1 + lag, n)

    out = np.full(n, np.nan)
    if warmup < n:
        out[warmup:] = corr_np[warmup:] - corr_np[warmup - lag : n - lag]
    return match_input(out, close1)


def deviation_from_predicted(
    close1: pd.Series | np.ndarray,
    close2: pd.Series | np.ndarray,
    lookback: int = 20,
    smooth_length: int = 0,
) -> pd.Series | np.ndarray:
    """
    Deviation of log(close1) from its OLS prediction based on log(close2),
    normalized by RMS error and compressed via the normal CDF.
    (COMP_VAR.CPP `VAR_DEVIATION`).

    Parameters
    ----------
    close1, close2 : pd.Series or np.ndarray
        Close prices — close1 is predicted from close2.
    lookback : int, default 20
        Rolling regression window (includes the current bar). Must be >= 3:
        a line through 2 points fits exactly, leaving only rounding residue.
    smooth_length : int, default 0
        Exponential smoothing period applied after computation.
        0 or 1 means no smoothing.

    Returns
    -------
    pd.Series or np.ndarray
        Deviation indicator in roughly [-50, 50]. The first `lookback - 1`
        values are NaN.
    """
    if lookback < 3:
        raise ValueError(f"lookback must be >= 3, got {lookback}")
    log1 = np.log(to_series(close1).to_numpy(dtype=float))
    log2 = np.log(to_series(close2).to_numpy(dtype=float))
    n = len(log1)
    warmup = min(lookback - 1, n)

    out = np.full(n, np.nan)
    if n <= warmup:
        return match_input(out, close1)

    y = sliding_window_view(log1, lookback)
    x = sliding_window_view(log2, lookback)
    xd = x - x.mean(axis=1, keepdims=True)
    yd = y - y.mean(axis=1, keepdims=True)

    xss = np.einsum("ij,ij->i", xd, xd)
    xyd = np.einsum("ij,ij->i", xd, yd)
    with np.errstate(divide="ignore", invalid="ignore"):
        coef = np.where(xss > 0.0, xyd / xss, 1.0)

    resid = yd - coef[:, None] * xd
    denom = np.sqrt(np.mean(resid * resid, axis=1))
    factor = 1.0 / lookback ** (1.0 / 6.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        out[warmup:] = np.where(
            denom > 0.0,
            100.0 * norm.cdf(factor * resid[:, -1] / denom) - 50.0,
            0.0,
        )

    if smooth_length > 1:
        alpha = 2.0 / (smooth_length + 1.0)
        out[warmup:] = _ema_skip_nan(out[warmup:], alpha)

    return match_input(out, close1)


def _build_purify_features(
    log_predictor: np.ndarray,
    trend_length: int,
    accel_length: int,
    vol_length: int,
) -> np.ndarray:
    """Precompute the per-bar design matrix columns (enabled predictors + intercept)."""
    n = len(log_predictor)
    cols: list[np.ndarray] = []

    if trend_length > 0:
        leg1 = legendre_3(trend_length)[0]
        col = np.full(n, np.nan)
        if n >= trend_length:
            col[trend_length - 1 :] = sliding_window_view(log_predictor, trend_length) @ leg1
        cols.append(col)

    if accel_length > 0:
        leg2 = legendre_3(accel_length)[1]
        col = np.full(n, np.nan)
        if n >= accel_length:
            col[accel_length - 1 :] = sliding_window_view(log_predictor, accel_length) @ leg2
        cols.append(col)

    if vol_length > 0:
        col = np.full(n, np.nan)
        if n >= vol_length:
            abs_diff = np.abs(np.diff(log_predictor))
            col[vol_length - 1 :] = sliding_window_view(abs_diff, vol_length - 1).mean(axis=1)
        cols.append(col)

    cols.append(np.ones(n, dtype=float))
    return np.column_stack(cols)


def purify(
    close1: pd.Series | np.ndarray,
    close2: pd.Series | np.ndarray,
    lookback: int = 126,
    trend_length: int = 20,
    accel_length: int = 20,
    vol_length: int = 30,
    use_log: bool = True,
) -> pd.Series | np.ndarray:
    """
    Purification: remove the component of close1 explained by inner-window
    functions (trend, acceleration, volatility) of close2, via rolling OLS.
    (PURIFY.CPP / COMP_VAR.CPP `VAR_PURIFY` / `VAR_LOG_PURIFY`).

    Parameters
    ----------
    close1, close2 : pd.Series or np.ndarray
        close1 is the predicted (purified) series; close2 is the predictor.
    lookback : int, default 126
        Primary lookback — number of training cases per bar. Must be at least
        the number of enabled predictors + 2: the regression has one column
        per predictor plus a constant, and with no more cases than columns it
        fits exactly and the output is 0.
    trend_length : int, default 20
        Inner-window lookback for the linear trend predictor. 0 to disable.
    accel_length : int, default 20
        Inner-window lookback for the quadratic acceleration predictor. 0 to disable.
    vol_length : int, default 30
        Inner-window lookback for the volatility predictor. 0 to disable.
    use_log : bool, default True
        Take log of the predicted series (close1). The predictor (close2) is
        always logged. True corresponds to the C++ LOG PURIFY variant.

    Returns
    -------
    pd.Series or np.ndarray
        Purified indicator in roughly [-50, 50]. The first
        `lookback + max(trend_length, accel_length, vol_length) - 1` values
        are NaN.
    """
    # 0 disables a predictor; otherwise each needs enough points to be defined
    for name, value, minimum in (("trend_length", trend_length, 2),
                                 ("accel_length", accel_length, 3),
                                 ("vol_length", vol_length, 2)):
        if value != 0 and value < minimum:
            raise ValueError(f"{name} must be 0 (disabled) or >= {minimum}, got {value}")
    npred = (trend_length > 0) + (accel_length > 0) + (vol_length > 0)
    if npred == 0:
        raise ValueError("at least one predictor lookback must be > 0")
    if lookback < npred + 2:
        raise ValueError(
            f"lookback must be >= predictors + 2 = {npred + 2} ({npred} predictors), got {lookback}"
        )

    c1_np = to_series(close1).to_numpy(dtype=float)
    c2_np = to_series(close2).to_numpy(dtype=float)
    n = len(c1_np)

    max_inner = max(trend_length, accel_length, vol_length)
    warmup = min(lookback + max_inner - 1, n)
    out = np.full(n, np.nan)
    if n <= warmup:
        return match_input(out, close1)

    log_predictor = np.log(c2_np)
    features = _build_purify_features(log_predictor, trend_length, accel_length, vol_length)
    target = np.log(c1_np) if use_log else c1_np

    # Window k covers bars [max_inner + k .. warmup + k], with current bar at position -1.
    x_windows = np.swapaxes(sliding_window_view(features[max_inner:], lookback, axis=0), 1, 2)
    y_windows = sliding_window_view(target[max_inner:], lookback)

    n_valid = len(y_windows)
    ncols = features.shape[1]
    rcond_scale = max(lookback, ncols) * np.finfo(float).eps
    chunk_size = max(1, min(n_valid, 2_000_000 // max(1, lookback * ncols)))

    for start in range(0, n_valid, chunk_size):
        stop = min(start + chunk_size, n_valid)
        A = x_windows[start:stop]  # (chunk, lookback, ncols)
        b = y_windows[start:stop]  # (chunk, lookback)

        # Batched SVD projection: U_r @ (U_r^T b) equals A @ lstsq(A, b) including rank-deficient cases.
        u, s, _ = np.linalg.svd(A, full_matrices=False)
        keep_mode = s > (rcond_scale * s[:, :1])
        proj = np.where(keep_mode, np.einsum("mlk,ml->mk", u, b), 0.0)
        residuals = b - np.einsum("mlk,mk->ml", u, proj)

        rmse = np.sqrt(np.mean(residuals * residuals, axis=1))
        out[warmup + start : warmup + stop] = 100.0 * norm.cdf(0.5 * residuals[:, -1] / (rmse + 1e-6)) - 50.0

    return match_input(out, close1)


def trend_diff(
    close1: pd.Series | np.ndarray,
    high1: pd.Series | np.ndarray,
    low1: pd.Series | np.ndarray,
    close2: pd.Series | np.ndarray,
    high2: pd.Series | np.ndarray,
    low2: pd.Series | np.ndarray,
    lookback: int = 20,
    atr_length: int = 252,
) -> pd.Series | np.ndarray:
    """
    Difference in linear trend between two markets.
    (COMP_VAR.CPP `VAR_TREND_DIFF`).

    Parameters
    ----------
    close1, high1, low1 : pd.Series or np.ndarray
        OHLC for market 1.
    close2, high2, low2 : pd.Series or np.ndarray
        OHLC for market 2.
    lookback : int, default 20
        Trend regression window.
    atr_length : int, default 252
        ATR normalization window.

    Returns
    -------
    pd.Series or np.ndarray
        Trend difference (market1 - market2). The first
        `max(lookback - 1, atr_length)` values are NaN.
    """
    t1 = trend(close1, high1, low1, kind="linear", lookback=lookback, atr_length=atr_length)
    t2 = trend(close2, high2, low2, kind="linear", lookback=lookback, atr_length=atr_length)
    t1_np = t1 if isinstance(t1, np.ndarray) else t1.to_numpy()
    t2_np = t2 if isinstance(t2, np.ndarray) else t2.to_numpy()
    return match_input(t1_np - t2_np, close1)


def cmma_diff(
    high1: pd.Series | np.ndarray,
    low1: pd.Series | np.ndarray,
    close1: pd.Series | np.ndarray,
    high2: pd.Series | np.ndarray,
    low2: pd.Series | np.ndarray,
    close2: pd.Series | np.ndarray,
    price_lookback: int = 20,
    atr_lookback: int = 252,
) -> pd.Series | np.ndarray:
    """
    Difference in CMMA between two markets.
    (COMP_VAR.CPP `VAR_CMMA_DIFF`).

    Parameters
    ----------
    high1, low1, close1 : pd.Series or np.ndarray
        Price series for market 1.
    high2, low2, close2 : pd.Series or np.ndarray
        Price series for market 2.
    price_lookback : int, default 20
        CMMA price lookback.
    atr_lookback : int, default 252
        ATR normalization window.

    Returns
    -------
    pd.Series or np.ndarray
        CMMA difference (market1 - market2). The first
        `max(price_lookback, atr_lookback)` values are NaN.
    """
    m1 = cmma(high1, low1, close1, price_lookback=price_lookback, atr_lookback=atr_lookback)
    m2 = cmma(high2, low2, close2, price_lookback=price_lookback, atr_lookback=atr_lookback)
    m1_np = m1 if isinstance(m1, np.ndarray) else m1.to_numpy()
    m2_np = m2 if isinstance(m2, np.ndarray) else m2.to_numpy()
    return match_input(m1_np - m2_np, close1)
