import numpy as np
import pandas as pd
from scipy.special import ndtr

from qkit.utils.smooth import ema as _ema
from qkit.utils.wrap import match_input, to_series


def _first_vol(volume_np: np.ndarray) -> int:
    """Index of the first bar with volume > 0, or len(volume_np) if none."""
    pos = np.where(volume_np > 0)[0]
    return int(pos[0]) if len(pos) > 0 else len(volume_np)


def intraday_intensity(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    volume: pd.Series | np.ndarray,
    lookback: int = 21,
    kind: str = "ii",
    n_to_smooth: int = 0,
) -> pd.Series | np.ndarray:
    """
    Intraday Intensity (II) or Chaikin's Money Flow (CMF): per-bar price-volume
    intensity, SMA-smoothed over `lookback` bars, then normalized by a volume baseline.
    (COMP_VAR.CPP `VAR_INTRADAY_INTENSITY` / `VAR_MONEY_FLOW`).

    Parameters
    ----------
    high, low, close, volume : pd.Series or np.ndarray
        OHLCV series (all same length).
    lookback : int, default 21
        SMA window for the numerator (and for CMF's denominator volume sum).
    kind : {"ii", "cmf"}, default "ii"
        "ii" — Intraday Intensity: normalize by an EMA of volume (window `n_to_smooth`).
            n_to_smooth=0 means no volume normalization (raw SMA-smoothed II).
        "cmf" — Chaikin's Money Flow: normalize by the SMA of volume (same `lookback`
            window); `n_to_smooth` is ignored.
    n_to_smooth : int, default 0
        Only used for kind="ii". EMA denominator window. 0 = no normalization.
        The EMA starts at the first bar with volume, so leading zero-volume
        bars do not drag it down.

    Returns
    -------
    pd.Series or np.ndarray
        The first `lookback - 1 + first_valid_volume_bar` values are NaN. A bar
        with `high == low` contributes 0 to the numerator.
    """
    if kind not in ("ii", "cmf"):
        raise ValueError(f"kind must be 'ii' or 'cmf', got {kind!r}")

    close_s = to_series(close)
    h = to_series(high).to_numpy()
    l = to_series(low).to_numpy()
    c = close_s.to_numpy()
    v = to_series(volume).to_numpy()
    n = len(c)

    first = _first_vol(v)

    hl_range = h - l
    # np.where evaluates both branches; the division is discarded where hl_range <= 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_ii = np.where(hl_range > 0, 100.0 * (2.0 * c - h - l) / hl_range * v, 0.0)
    raw_s = pd.Series(raw_ii, index=close_s.index)

    numerator = raw_s.rolling(lookback).mean() if lookback > 1 else raw_s.copy()

    if kind == "cmf":
        vol_s = pd.Series(v, index=close_s.index)
        vol_sma = vol_s.rolling(lookback).mean()
        out = numerator.where(vol_sma <= 0, numerator / vol_sma.replace(0, np.nan)).fillna(0.0)
    elif n_to_smooth > 0:
        alpha = 2.0 / (n_to_smooth + 1.0)
        vol_s = pd.Series(v, index=close_s.index)
        # Start at the first bar with volume (as `reactivity` does); bars before
        # it are NaN here and masked below.
        vol_ema = pd.Series(np.nan, index=close_s.index)
        vol_ema.iloc[first:] = vol_s.iloc[first:].ewm(alpha=alpha, adjust=False).mean().to_numpy()
        out = numerator.where(vol_ema <= 0, numerator / vol_ema.replace(0, np.nan)).fillna(0.0)
    else:
        out = numerator.copy()

    warmup = min(first + lookback - 1, n)
    out.iloc[:warmup] = np.nan
    return match_input(out.to_numpy(), close)


def reactivity(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    close: pd.Series | np.ndarray,
    volume: pd.Series | np.ndarray,
    lookback: int = 10,
    mult: int = 8,
) -> pd.Series | np.ndarray:
    """
    Gietzen's Reactivity: price momentum × aspect ratio (relative range / relative
    volume) normalized by smoothed range, compressed through the normal CDF.
    (COMP_VAR.CPP `VAR_REACTIVITY`).

    Parameters
    ----------
    high, low, close, volume : pd.Series or np.ndarray
        OHLCV series (all same length).
    lookback : int, default 10
        Lookback for price momentum and range/volume EMA smoothing factor.
    mult : int, default 8
        Smoothing multiplier; EMA constant alpha = 2 / (lookback * mult + 1).

    Returns
    -------
    pd.Series or np.ndarray
        Reactivity in roughly [-50, 50]. The first `lookback + first_valid_volume_bar`
        values are NaN.
    """
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    v = np.asarray(volume, dtype=float)
    n = len(c)

    first = _first_vol(v)
    warmup = min(first + lookback, n)
    out = np.full(n, np.nan)
    if warmup >= n:
        return match_input(out, close)

    # Expanding HH/LL during the first `lookback` active bars, then rolling over `lookback + 1`.
    h_act = pd.Series(h[first:])
    l_act = pd.Series(l[first:])
    bar_range = (
        h_act.rolling(lookback + 1, min_periods=1).max().to_numpy()
        - l_act.rolling(lookback + 1, min_periods=1).min().to_numpy()
    )

    alpha = 2.0 / (lookback * mult + 1.0)
    smoothed_range = _ema(bar_range, alpha)
    smoothed_volume = _ema(v[first:], alpha)

    r = bar_range[lookback:]
    sr = smoothed_range[lookback:]
    sv = smoothed_volume[lookback:]
    v_cur = v[warmup:]

    pos_vol = (v_cur > 0.0) & (sv > 0.0)
    safe_v = np.where(pos_vol, v_cur, 1.0)
    safe_sv = np.where(pos_vol, sv, 1.0)
    aspect_ratio = np.where(pos_vol, (r / (sr + 1e-60)) / (safe_v / safe_sv), 1.0)

    scaled = aspect_ratio * (c[warmup:] - c[first : n - lookback]) / (sr + 1e-60)
    out[warmup:] = 100.0 * ndtr(0.6 * scaled) - 50.0
    return match_input(out, close)


def price_volume_fit(
    close: pd.Series | np.ndarray,
    volume: pd.Series | np.ndarray,
    lookback: int = 20,
) -> pd.Series | np.ndarray:
    """
    Price Volume Fit: OLS slope of log(close) on log(volume+1) over a rolling window,
    compressed through the normal CDF. (COMP_VAR.CPP `VAR_PRICE_VOLUME_FIT`).

    Parameters
    ----------
    close, volume : pd.Series or np.ndarray
    lookback : int, default 20
        Regression window (current bar included).

    Returns
    -------
    pd.Series or np.ndarray
        PVFIT in roughly [-50, 50]. The first `lookback - 1 + first_valid_volume_bar`
        values are NaN.
    """
    close_s = to_series(close)
    vol_s = to_series(volume)
    v = vol_s.to_numpy()
    n = len(v)

    first = _first_vol(v)

    lv = pd.Series(np.log(v + 1.0), index=close_s.index)
    lc = pd.Series(np.log(close_s.to_numpy()), index=close_s.index)

    # OLS slope = cov(lv, lc) / var(lv), both population-style (ddof=0)
    xss = lv.rolling(lookback).var(ddof=0) * lookback  # sum of squared deviations
    xy = lv.rolling(lookback).cov(lc, ddof=0) * lookback  # sum of cross products
    coef = (xy / (xss + 1e-30)).to_numpy()

    out = np.full(n, np.nan)
    warmup = min(first + lookback - 1, n)
    out[warmup:] = 100.0 * ndtr(9.0 * coef[warmup:]) - 50.0
    return match_input(out, close)


def vw_ma_ratio(
    close: pd.Series | np.ndarray,
    volume: pd.Series | np.ndarray,
    lookback: int = 20,
) -> pd.Series | np.ndarray:
    """
    Volume-Weighted MA Ratio: log of VWMA/SMA normalized by sqrt(lookback), compressed
    through the normal CDF. (COMP_VAR.CPP `VAR_VOLUME_WEIGHTED_MA_RATIO`).

    Parameters
    ----------
    close, volume : pd.Series or np.ndarray
    lookback : int, default 20

    Returns
    -------
    pd.Series or np.ndarray
        VWR in roughly [-50, 50]. The first `lookback - 1 + first_valid_volume_bar`
        values are NaN.
    """
    close_s = to_series(close)
    vol_s = to_series(volume)
    v = vol_s.to_numpy()
    n = len(v)

    first = _first_vol(v)

    vc_sum = (vol_s * close_s).rolling(lookback).sum()  # sum(vol*close) = VWMA numerator
    c_sum = close_s.rolling(lookback).sum()             # sum(close) = SMA denominator (times lb)
    v_sum = vol_s.rolling(lookback).sum()               # sum(vol) = VWMA denominator

    valid = (v_sum > 0.0).to_numpy()
    # log(VWMA/SMA) = log(lookback * vc_sum / (v_sum * c_sum))
    ratio_arg = (lookback * vc_sum / (v_sum * c_sum)).to_numpy()
    log_ratio = np.where(valid, np.log(np.where(valid, ratio_arg, 1.0)), 0.0)
    raw = 1000.0 * log_ratio / np.sqrt(lookback)

    out = np.full(n, np.nan)
    warmup = min(first + lookback - 1, n)
    out[warmup:] = np.where(valid[warmup:], 100.0 * ndtr(raw[warmup:]) - 50.0, 0.0)
    return match_input(out, close)


def normalized_obv(
    close: pd.Series | np.ndarray,
    volume: pd.Series | np.ndarray,
    lookback: int = 100,
    delta_length: int = 0,
) -> pd.Series | np.ndarray:
    """
    Normalized On-Balance Volume (optionally differenced for Delta OBV): windowed signed
    volume ratio * sqrt(lookback), compressed through the normal CDF.
    (COMP_VAR.CPP `VAR_NORMALIZED_ON_BALANCE_VOLUME` / `VAR_DELTA_ON_BALANCE_VOLUME`).

    Parameters
    ----------
    close, volume : pd.Series or np.ndarray
    lookback : int, default 100
        Rolling window for the OBV accumulation.
    delta_length : int, default 0
        If > 0, output is the change in Normalized OBV over `delta_length` bars
        (Delta OBV); 0 means plain Normalized OBV.

    Returns
    -------
    pd.Series or np.ndarray
        NormOBV in roughly [-50, 50]; or DeltaOBV if delta_length > 0. The first
        `lookback + first_valid_volume_bar` (plus `delta_length` for Delta OBV)
        values are NaN.
    """
    close_s = to_series(close)
    vol_s = to_series(volume)
    v = vol_s.to_numpy()
    n = len(v)

    first = _first_vol(v)

    sign_vol = vol_s * np.sign(close_s.diff())
    signed_sum = sign_vol.rolling(lookback).sum()
    total_sum = vol_s.rolling(lookback).sum()

    total_np = total_sum.to_numpy()
    ratio_np = np.where(total_np > 0, signed_sum.to_numpy() / np.where(total_np > 0, total_np, 1.0), 0.0)
    nobv_np = 100.0 * ndtr(0.6 * np.sqrt(lookback) * ratio_np) - 50.0

    warmup = min(first + lookback, n)
    nobv_np[:warmup] = np.nan

    if delta_length > 0:
        nobv_s = pd.Series(nobv_np, index=close_s.index)
        delta_s = nobv_s - nobv_s.shift(delta_length)
        out_np = delta_s.to_numpy(copy=True)  # copy: pandas>=3 views are read-only
        extra = min(warmup + delta_length, n)
        out_np[:extra] = np.nan
    else:
        out_np = nobv_np

    return match_input(out_np, close)


def normalized_volume_index(
    close: pd.Series | np.ndarray,
    volume: pd.Series | np.ndarray,
    lookback: int = 100,
    kind: str = "pvi",
) -> pd.Series | np.ndarray:
    """
    Normalized Positive/Negative Volume Index: windowed log-return accumulation on
    high-volume (PVI) or low-volume (NVI) days, normalized by volatility, compressed
    through the normal CDF.
    (COMP_VAR.CPP `VAR_NORMALIZED_POSITIVE_VOLUME_INDEX` / `VAR_NORMALIZED_NEGATIVE_VOLUME_INDEX`).

    Parameters
    ----------
    close, volume : pd.Series or np.ndarray
    lookback : int, default 100
        Indicator lookback (rolling accumulation window).
    kind : {"pvi", "nvi"}, default "pvi"
        "pvi" — accumulate on bars where volume exceeded the prior bar.
        "nvi" — accumulate on bars where volume fell below the prior bar.

    Returns
    -------
    pd.Series or np.ndarray
        NormPVI or NormNVI in roughly [-50, 50]. The first
        `max(2*lookback, 250) + first_valid_volume_bar` values are NaN.
    """
    if kind not in ("pvi", "nvi"):
        raise ValueError(f"kind must be 'pvi' or 'nvi', got {kind!r}")

    close_s = to_series(close)
    vol_s = to_series(volume)
    v = vol_s.to_numpy()
    n = len(v)

    first = _first_vol(v)

    volatility_length = max(2 * lookback, 250)

    log_ret = pd.Series(np.log(close_s.to_numpy()), index=close_s.index).diff()
    vol_change = vol_s.diff()

    if kind == "pvi":
        contrib = log_ret.where(vol_change > 0, 0.0)
    else:
        contrib = log_ret.where(vol_change < 0, 0.0)

    raw_np = (contrib.rolling(lookback).sum() / np.sqrt(lookback)).to_numpy()
    vol_std_np = log_ret.rolling(volatility_length).std(ddof=0).to_numpy()

    valid = vol_std_np > 0
    out = np.full(n, np.nan)
    warmup = min(first + volatility_length, n)
    out[warmup:] = np.where(
        valid[warmup:],
        100.0 * ndtr(0.5 * raw_np[warmup:] / np.where(valid[warmup:], vol_std_np[warmup:], 1.0)) - 50.0,
        0.0,
    )
    return match_input(out, close)


def volume_momentum(
    volume: pd.Series | np.ndarray,
    short_length: int = 10,
    mult: int = 10,
) -> pd.Series | np.ndarray:
    """
    Volume Momentum: log ratio of short-term to long-term mean volume, compressed through
    the normal CDF. (COMP_VAR.CPP `VAR_VOLUME_MOMENTUM`).

    Parameters
    ----------
    volume : pd.Series or np.ndarray
        Volume series.
    short_length : int, default 10
        Short-term lookback for mean volume.
    mult : int, default 10
        Long-term lookback is `short_length * mult`. Must be >= 2.

    Returns
    -------
    pd.Series or np.ndarray
        Volume momentum in roughly [-50, 50]. The first
        `short_length * mult - 1 + first_valid_volume_bar` values are NaN.
    """
    if mult < 2:
        raise ValueError(f"mult must be >= 2, got {mult}")

    vol_s = to_series(volume)
    v = vol_s.to_numpy()
    n = len(v)

    first = _first_vol(v)
    long_length = short_length * mult

    short_np = vol_s.rolling(short_length).mean().to_numpy()
    long_np = vol_s.rolling(long_length).mean().to_numpy()

    valid = (short_np > 0) & (long_np > 0)
    denom = mult ** (1.0 / 3.0)
    raw = np.where(valid, np.log(np.where(valid, short_np / np.where(valid, long_np, 1.0), 1.0)), 0.0)

    out = np.full(n, np.nan)
    warmup = min(first + long_length - 1, n)
    out[warmup:] = np.where(valid[warmup:], 100.0 * ndtr(3.0 * raw[warmup:] / denom) - 50.0, 0.0)
    return match_input(out, volume)
