import math

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import gammainc
from scipy.stats import norm

from qkit.utils.wrap import match_input, to_series

_VALID_FTI_KINDS = {"fti", "filtered", "width", "best_period"}
_POTTER_P310 = np.array([0.35577019, 0.2436983, 0.07211497, 0.00630165])


def _encode_binary_words(up_moves: np.ndarray, word_length: int) -> np.ndarray:
    """Pack overlapping binary slices of length `word_length` into integer codes."""
    windows = sliding_window_view(up_moves, word_length)
    weights = (1 << np.arange(word_length - 1, -1, -1, dtype=np.intp))
    return windows @ weights


def _rolling_bin_counts(codes: np.ndarray, n_bins: int, window_obs: int) -> np.ndarray:
    """Count occurrences of integer codes in `[0, n_bins)` over every sliding window."""
    n_codes = len(codes)
    cum = np.zeros((n_codes + 1, n_bins), dtype=np.int32)
    cum[np.arange(1, n_codes + 1), codes] = 1
    np.cumsum(cum, axis=0, out=cum)
    return cum[window_obs:] - cum[:-window_obs]


def _raw_entropy(x: np.ndarray, word_length: int) -> float:
    """Relative entropy of binary price-change words in *reverse-chrono* `x`."""
    arr = np.asarray(x, dtype=float)
    up_moves = (arr[:-1] > arr[1:]).astype(np.intp)
    codes = _encode_binary_words(up_moves, word_length)
    n_bins = 1 << word_length
    counts = np.bincount(codes, minlength=n_bins)
    probs = counts[counts > 0] / len(codes)
    return float(-np.sum(probs * np.log(probs)) / math.log(n_bins))


def _raw_mutual_information(x: np.ndarray, word_length: int) -> float:
    """Mutual information between current price direction and historical pattern
    in *reverse-chrono* `x`."""
    arr = np.asarray(x, dtype=float)
    up_moves = (arr[:-1] > arr[1:]).astype(np.intp)
    # Leading bit is the current (dependent) direction; trailing bits are prior moves.
    codes = _encode_binary_words(up_moves, word_length + 1)
    n_hist = 1 << word_length
    counts = np.bincount(codes, minlength=2 * n_hist).reshape(2, n_hist)
    n_obs = len(codes)

    joint = counts / n_obs
    dep_marg = joint.sum(axis=1, keepdims=True)
    hist_marg = joint.sum(axis=0, keepdims=True)
    expected = dep_marg * hist_marg
    nonzero = counts > 0
    return float(np.sum(joint[nonzero] * np.log(joint[nonzero] / expected[nonzero])))


def rolling_entropy(
    close: pd.Series | np.ndarray,
    word_length: int = 2,
    mult: int = 10,
) -> pd.Series | np.ndarray:
    """
    Rolling relative entropy of binary price-change patterns.
    (INFORM.CPP / COMP_VAR.CPP `VAR_ENTROPY`).

    Parameters
    ----------
    close : pd.Series or np.ndarray
        Close price series.
    word_length : int, default 2
        Number of consecutive binary comparisons per observation.
    mult : int, default 10
        Expected average observations per bin; controls window size.

    Returns
    -------
    pd.Series or np.ndarray
        Transformed entropy in roughly [-50, 50]. The first
        `mult * 2^word_length` values are NaN.
    """
    if word_length < 1:
        raise ValueError(f"word_length must be >= 1, got {word_length}")
    if mult < 1:
        raise ValueError(f"mult must be >= 1, got {mult}")

    prices = to_series(close).to_numpy(dtype=float)
    n = len(prices)
    n_bins = 1 << word_length
    window_moves = mult * n_bins
    out = np.full(n, np.nan)
    if n <= window_moves:
        return match_input(out, close)

    up_moves = (prices[1:] > prices[:-1]).astype(np.intp)
    codes = _encode_binary_words(up_moves, word_length)
    window_obs = window_moves - word_length + 1
    counts = _rolling_bin_counts(codes, n_bins, window_obs)

    probs = counts / window_obs
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(counts > 0, -probs * np.log(probs), 0.0)
    rel_entropy = terms.sum(axis=1) / math.log(n_bins)

    if word_length == 1:
        scaled = 1.0 - np.exp(np.log(1.00000001 - rel_entropy) / 5.0)
        center = 0.6
    else:
        scaled = 1.0 - np.exp(np.log(np.maximum(1.0 - rel_entropy, 1e-30)) / word_length)
        center = 1.0 / word_length + 0.35

    out[window_moves:] = 100.0 * norm.cdf(8.0 * (scaled - center)) - 50.0
    return match_input(out, close)


def rolling_mutual_information(
    close: pd.Series | np.ndarray,
    word_length: int = 2,
    mult: int = 10,
) -> pd.Series | np.ndarray:
    """
    Rolling mutual information between current price direction and historical
    binary patterns. (INFORM.CPP / COMP_VAR.CPP `VAR_MUTUAL_INFORMATION`).

    Parameters
    ----------
    close : pd.Series or np.ndarray
        Close price series.
    word_length : int, default 2
        Number of historical binary comparisons per observation.
    mult : int, default 10
        Expected average observations per bin; controls window size.

    Returns
    -------
    pd.Series or np.ndarray
        Transformed mutual information in roughly [-50, 50]. The first
        `mult * 2^(word_length+1)` values are NaN.
    """
    if word_length < 1:
        raise ValueError(f"word_length must be >= 1, got {word_length}")
    if mult < 1:
        raise ValueError(f"mult must be >= 1, got {mult}")

    prices = to_series(close).to_numpy(dtype=float)
    n = len(prices)
    n_hist = 1 << word_length
    n_joint = 2 * n_hist
    window_moves = mult * n_joint
    out = np.full(n, np.nan)
    if n <= window_moves:
        return match_input(out, close)

    up_moves = (prices[1:] > prices[:-1]).astype(np.intp)
    # Pair each dependent move (MSB) with its preceding `word_length` moves (lower bits).
    hist_codes = _encode_binary_words(up_moves[:-1], word_length)
    dep_bits = up_moves[word_length:]
    joint_codes = (dep_bits << word_length) | hist_codes

    window_obs = window_moves - word_length
    counts = _rolling_bin_counts(joint_codes, n_joint, window_obs).reshape(-1, 2, n_hist)

    joint = counts / window_obs
    dep_marg = joint.sum(axis=2, keepdims=True)
    hist_marg = joint.sum(axis=1, keepdims=True)
    expected = dep_marg * hist_marg
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(counts > 0, joint * np.log(joint / expected), 0.0)
    raw_mi = terms.sum(axis=(1, 2))

    scaled = raw_mi * mult * math.sqrt(word_length) - 0.12 * word_length - 0.04
    out[window_moves:] = 100.0 * norm.cdf(3.0 * scaled) - 50.0
    return match_input(out, close)


def _lowpass_half_kernels(
    min_period: int,
    max_period: int,
    half_length: int,
) -> np.ndarray:
    """One-sided symmetric FIR lowpass kernels with Potter's P310 window.

    Returns an array of shape ``(n_periods, half_length + 1)`` where column 0 is
    the center tap and columns ``1..half_length`` are the symmetric wing taps.
    """
    periods = np.arange(min_period, max_period + 1, dtype=float)[:, None]
    offsets = np.arange(1, half_length + 1, dtype=float)[None, :]

    center = 2.0 / periods
    wings = np.sin(offsets * (2.0 * math.pi / periods)) / (offsets * math.pi)
    wings[:, -1] *= 0.5

    harmonics = np.arange(1, 4, dtype=float)[:, None]
    angles = offsets * (math.pi / half_length)
    window = _POTTER_P310[0] + 2.0 * (_POTTER_P310[1:] @ np.cos(harmonics * angles))
    wings *= window

    gain = center + 2.0 * wings.sum(axis=1, keepdims=True)
    return np.concatenate([center, wings], axis=1) / gain


def _linear_extrapolate_windows(windows: np.ndarray, half_length: int) -> np.ndarray:
    """Extend each lookback window rightwards by `half_length` bars via OLS on its tail."""
    tail = windows[:, -(half_length + 1) :]
    x_fit = np.arange(-half_length, 1, dtype=float)
    x_mean = -0.5 * half_length
    x_centered = x_fit - x_mean
    y_mean = tail.mean(axis=1)
    slope = ((tail - y_mean[:, None]) @ x_centered) / float(np.dot(x_centered, x_centered))

    x_future = np.arange(1, half_length + 1, dtype=float) - x_mean
    extension = y_mean[:, None] + slope[:, None] * x_future[None, :]
    return np.concatenate([windows, extension], axis=1)


def _score_fti_chunk(
    log_windows: np.ndarray,
    half_kernels: np.ndarray,
    half_length: int,
    beta: float,
    noise_cut: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate all candidate periods on a batch of log-price windows.

    Returns ``(best_fti, best_filtered, best_width, best_period_idx)`` for each window.
    """
    extended = _linear_extrapolate_windows(log_windows, half_length)
    taps = sliding_window_view(extended, 2 * half_length + 1, axis=1)
    # Exploit filter symmetry: fold left and right wings before the dot product.
    folded = np.empty((*taps.shape[:2], half_length + 1), dtype=float)
    folded[:, :, 0] = taps[:, :, half_length]
    folded[:, :, 1:] = taps[:, :, half_length + 1 :] + taps[:, :, half_length - 1 :: -1]
    smoothed = folded @ half_kernels.T  # (n_bars, channel_len, n_periods)

    n_bars, channel_len, n_periods = smoothed.shape
    residuals = np.abs(log_windows[:, half_length:, None] - smoothed)
    width_rank = min(max(int(beta * (channel_len + 1)) - 1, 0), channel_len - 1)
    width = np.partition(residuals, width_rank, axis=1)[:, width_rank, :]

    # Detect alternating swing legs across the channel for every (bar, period) in parallel.
    legs = np.zeros((channel_len, n_bars, n_periods), dtype=float)
    direction = np.zeros((n_bars, n_periods), dtype=np.int8)
    pivot = smoothed[:, 0, :].copy()

    for step in range(1, channel_len - 1):
        curr = smoothed[:, step, :]
        prev = smoothed[:, step - 1, :]

        unset = direction == 0
        rev_up = (direction == 1) & (curr > prev)
        rev_dn = (direction == -1) & (curr < prev)

        if np.any(unset):
            init_dir = np.where(curr > pivot, -1, np.where(curr < pivot, 1, 0))
            direction = np.where(unset, init_dir, direction)

        if np.any(rev_up):
            legs[step] = np.where(rev_up, pivot - prev, legs[step])
            direction = np.where(rev_up, -1, direction)
            pivot = np.where(rev_up, prev, pivot)

        if np.any(rev_dn):
            legs[step] = np.where(rev_dn, prev - pivot, legs[step])
            direction = np.where(rev_dn, 1, direction)
            pivot = np.where(rev_dn, prev, pivot)

    if channel_len > 2:
        active = direction != 0
        legs[-1] = np.where(active, np.abs(pivot - smoothed[:, -1, :]), 0.0)

    longest_leg = legs.max(axis=0)
    keep = legs > (noise_cut * longest_leg)[None, :, :]
    n_good = keep.sum(axis=0)
    leg_sum = np.where(keep, legs, 0.0).sum(axis=0)
    fti_scores = np.where(n_good > 0, (leg_sum / np.maximum(n_good, 1)) / (width + 1e-5), 0.0)

    # Global max is always an endpoint or interior local peak; argmax preserves lowest-index ties.
    best_idx = np.argmax(fti_scores, axis=1)
    rows = np.arange(n_bars)
    return (
        fti_scores[rows, best_idx],
        smoothed[rows, -1, best_idx],
        width[rows, best_idx],
        best_idx,
    )


def fti(
    close: pd.Series | np.ndarray,
    lookback: int = 50,
    half_length: int = 15,
    min_period: int = 5,
    max_period: int = 30,
    kind: str = "fti",
) -> pd.Series | np.ndarray:
    """
    Khalsa's Follow-Through Index: measures the degree to which trends within
    a lookback window tend to continue before reversing, relative to noise.
    (FTI.CPP / COMP_VAR.CPP `VAR_FTI_*`).

    Parameters
    ----------
    close : pd.Series or np.ndarray
        Close price series.
    lookback : int, default 50
        Number of bars in the lookback window.
    half_length : int, default 15
        Number of FIR filter coefficients on each side of center.
    min_period : int, default 5
        Shortest lowpass filter period to test.
    max_period : int, default 30
        Longest lowpass filter period to test.
    kind : {"fti", "filtered", "width", "best_period"}, default "fti"
        Which output to return:
        - "fti": the main FTI indicator, compressed via incomplete gamma.
        - "filtered": the smoothed (log-domain -> exp) price at the best period.
        - "width": noise band width, back-transformed from log domain.
        - "best_period": the period with maximum FTI.

    Returns
    -------
    pd.Series or np.ndarray
        FTI indicator (or auxiliary). The first `lookback - 1` values are NaN.
    """
    if kind not in _VALID_FTI_KINDS:
        raise ValueError(f"kind must be one of {sorted(_VALID_FTI_KINDS)}, got {kind!r}")
    if min_period < 2:
        raise ValueError(f"min_period must be >= 2, got {min_period}")
    if max_period < min_period:
        raise ValueError(f"max_period must be >= min_period, got {max_period}")
    if 2 * half_length < max_period:
        raise ValueError(
            f"2 * half_length must be >= max_period "
            f"(got 2*{half_length}={2*half_length} < {max_period})"
        )
    if lookback - half_length < 2:
        raise ValueError(
            f"lookback - half_length must be >= 2 "
            f"(got {lookback} - {half_length} = {lookback - half_length})"
        )

    prices = to_series(close).to_numpy(dtype=float)
    n = len(prices)
    warmup = min(lookback - 1, n)
    out = np.full(n, np.nan)
    if n <= warmup:
        return match_input(out, close)

    beta = 0.95
    noise_cut = 0.20
    half_kernels = _lowpass_half_kernels(min_period, max_period, half_length)
    log_windows = sliding_window_view(np.log(prices), lookback)
    n_valid = len(log_windows)

    # Chunk bars so peak working memory stays modest even on long intraday series.
    channel_len = lookback - half_length
    n_periods = len(half_kernels)
    chunk_size = max(1, min(n_valid, 2_000_000 // max(1, channel_len * n_periods)))

    for start in range(0, n_valid, chunk_size):
        stop = min(start + chunk_size, n_valid)
        raw_fti, filt, width, best_idx = _score_fti_chunk(
            log_windows[start:stop], half_kernels, half_length, beta, noise_cut
        )
        dst = slice(warmup + start, warmup + stop)
        if kind == "fti":
            out[dst] = 100.0 * gammainc(2.0, raw_fti / 3.0) - 50.0
        elif kind == "filtered":
            out[dst] = np.exp(filt)
        elif kind == "width":
            out[dst] = 0.5 * (np.exp(filt + width) - np.exp(filt - width))
        elif kind == "best_period":
            out[dst] = min_period + best_idx

    return match_input(out, close)
