import numpy as np
import pandas as pd


def entropy(x: np.ndarray | pd.Series, n_bins: int | None = None) -> float:
    """
    Relative (proportional) entropy of a distribution.

    Partitions the values into equally spaced bins, computes the Shannon
    entropy, and normalizes by log(n_bins) so the result lies in [0, 1].
    A value close to 1.0 means the indicator uses its full range evenly;
    below ~0.5 signals poor information-carrying capacity.

    Parameters
    ----------
    x : np.ndarray or pd.Series
        Indicator or signal values.
    n_bins : int or None, default None
        Number of equal-width bins.  When None, chosen automatically
        based on sample size: 20 for n >= 10 000, 10 for n >= 1 000,
        5 for n >= 100, 3 otherwise. Must be >= 2 when given: the
        normalizer log(n_bins) is 0 for one bin.

    Returns
    -------
    float
        Relative entropy in [0, 1].
    """
    if n_bins is not None and n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.nan

    if n_bins is None:
        if n >= 10_000:
            n_bins = 20
        elif n >= 1_000:
            n_bins = 10
        elif n >= 100:
            n_bins = 5
        else:
            n_bins = 3

    counts, _ = np.histogram(x, bins=n_bins)
    probs = counts / counts.sum()
    mask = counts > 0
    return float(-np.sum(probs[mask] * np.log(probs[mask])) / np.log(n_bins))


def iqr_ratio(
    x: np.ndarray | pd.Series,
    q: tuple[float, float] = (0.25, 0.75),
) -> float:
    """
    Range-to-IQR ratio measuring outlier contamination.

    The interquartile range (IQR) captures the "natural" spread of a
    distribution while being robust to outliers. When the full range is
    much larger than the IQR, heavy tails or outliers dominate.  Ratios
    of 2-3 are healthy; above ~5 warrants investigation.

    Parameters
    ----------
    x : np.ndarray or pd.Series
        Indicator or signal values.
    q : tuple of float, default (0.25, 0.75)
        Lower and upper quantile boundaries for the IQR.

    Returns
    -------
    float
        (max - min) / (q_hi - q_lo). NaN for fewer than 2 finite values or a
        constant series; inf when the IQR is zero but the range is not (a
        spike on an otherwise flat series).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan

    q_lo, q_hi = np.quantile(x, q)
    iqr = q_hi - q_lo
    value_range = x.max() - x.min()
    if value_range == 0:
        return np.nan
    if iqr == 0:
        return np.inf
    return float(value_range / iqr)
