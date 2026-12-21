from typing import Callable, Tuple

import numpy as np
from scipy.stats import norm


def _bca_level(z0: float, z: float, accel: float, fallback: float) -> float:
    """BCa-adjusted percentile level for the normal quantile `z`.

    When ``1 - accel * (z0 + z) <= 0`` the BCa mapping has passed its
    singularity and would flip direction; return `fallback` (0 for a lower
    bound, 1 for an upper bound), the conservative limit.
    """
    denom = 1.0 - accel * (z0 + z)
    if denom <= 0.0:
        return fallback
    return norm.cdf(z0 + (z0 + z) / denom)


def boot_conf_BCa(
    returns: np.ndarray,
    stat_func: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 1_000,
    low_conf: float = 0.10,
    high_conf: float = 0.90,
    random_state: int | None = None,
    show_progress: bool = False,
) -> Tuple[float, float]:
    """
    Bias-corrected accelerated (BCa) bootstrap confidence interval.

    Adjusts the percentile bootstrap for "Bias" (the difference between the
    bootstrap median and the sample statistic) and "Acceleration" (the rate
    at which the standard error changes relative to the true parameter,
    estimated via jackknife) (BOOT_CONF.CPP).

    Args:
        returns (np.ndarray): Series of log returns (index ignored).
        stat_func (callable, optional): Statistic to bound. Defaults to sample mean.
        n_boot (int): Number of bootstrap replications.
        low_conf (float): P(parameter <= bound_low); typically < 0.5.
        high_conf (float): P(parameter <= bound_high); typically > 0.5.
        random_state (int, optional): Seed for reproducibility.
        show_progress (bool, optional): Show tqdm progress bar.

    Returns:
        tuple[float, float]: (bound_low, bound_high) as floats in the same units as `returns`.

    Raises:
        ValueError: If `returns` has fewer than 2 observations (the jackknife
            needs at least 2), `n_boot` is below 2, or the levels do not
            satisfy 0 < low_conf < high_conf < 1.
    """
    x = np.asarray(returns, dtype=float)
    n = x.size
    if n < 2:
        raise ValueError(f"returns must have at least 2 observations, got {n}")
    if n_boot < 2:
        raise ValueError(f"n_boot must be >= 2, got {n_boot}")
    if not 0.0 < low_conf < high_conf < 1.0:
        raise ValueError(
            f"need 0 < low_conf < high_conf < 1, got low_conf={low_conf}, high_conf={high_conf}"
        )

    if show_progress:
        from qkit.utils.progress import tqdm

        loop = tqdm(range(n_boot), desc="BCa bootstrap", unit="rep")
    else:
        loop = range(n_boot)

    rng = np.random.default_rng(random_state)

    theta_hat = stat_func(x)

    boot_stats = np.empty(n_boot, dtype=float)
    lt_count = 0

    for b in loop:
        sample = rng.choice(x, size=n, replace=True)
        bs_stat = stat_func(sample)
        boot_stats[b] = bs_stat
        if bs_stat < theta_hat:
            lt_count += 1

    # bias-correction
    # keep it away from 0 or B to avoid +/-Inf
    lt_count = max(1, min(lt_count, n_boot - 1))
    z0 = norm.ppf(lt_count / n_boot)

    # jackknife for acceleration
    jack = np.empty(n, dtype=float)
    for i in range(n):
        jack[i] = stat_func(np.delete(x, i))

    theta_dot = jack.mean()
    diffs = theta_dot - jack
    numer = np.sum(diffs**3)
    denom = 6.0 * (np.sum(diffs**2) ** 1.5) + 1e-60  # avoid div by 0
    accel = numer / denom

    # transform confidences via BCa formula
    z_lo, z_hi = norm.ppf(low_conf), norm.ppf(high_conf)

    alo = _bca_level(z0, z_lo, accel, fallback=0.0)
    ahi = _bca_level(z0, z_hi, accel, fallback=1.0)

    # percentile lookup
    boot_sorted = np.sort(boot_stats)
    B_plus1 = n_boot + 1

    # low bound: alo < 0.5
    k_lo = int(alo * B_plus1) - 1
    k_lo = min(max(k_lo, 0), n_boot - 1)
    bound_low = boot_sorted[k_lo]

    # high bound: ahi > 0.5 (book flips index)
    k_hi = int((1.0 - ahi) * B_plus1) - 1
    k_hi = min(max(k_hi, 0), n_boot - 1)
    bound_high = boot_sorted[-1 - k_hi]

    return bound_low, bound_high


def bootstrap_drawdowns(
    x: np.ndarray,
    n_draws: int,
    n_reps: int = 10_000,
    block: int = 1,
    random_state: int | None = None,
) -> np.ndarray:
    """
    Bootstrap the distribution of maximum drawdown over a window of `n_draws`
    increments.

    For each of `n_reps` replications, draws `n_draws` values with replacement
    from `x` and computes the maximum peak-to-trough drop of their cumulative
    sum. The running peak is initialized at 0.0, so a replication that never
    makes a new high is still measured as a drawdown from the first increment
    (BOOTDD.CPP drawdown()).

    Works on any *additive* quantity whose cumsum traces the equity path:
    log returns, or R-multiples (per-trade P&L divided by initial risk), in
    which case the result is in R units.

    Args:
        x (np.ndarray): Additive increments to resample (index ignored).
        n_draws (int): Length of the drawdown window. Need not be <= len(x),
            since sampling is with replacement.
        n_reps (int, optional): Number of replications. Defaults to 10,000.
        block (int, optional): Block length for a circular moving-block
            bootstrap. Defaults to 1 (iid resampling). Use block > 1 when the
            increments are serially dependent: iid resampling scatters
            clustered losses and therefore systematically understates
            drawdown.
        random_state (int | None, optional): Random seed for reproducibility.

    Returns:
        np.ndarray: `n_reps` maximum drawdowns as **positive magnitudes**, in
        the same units as `x`, in replication order (unsorted).

    Notes:
        The percent-of-peak conversion in `max_log_drawdown(as_percentage=True)`
        assumes log returns and is meaningless for R-multiples, so it
        is deliberately not offered here.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("x must be non-empty")
    if n_draws <= 0:
        raise ValueError("n_draws must be > 0")
    if n_reps <= 0:
        raise ValueError("n_reps must be > 0")
    if block <= 0:
        raise ValueError("block must be > 0")

    rng = np.random.default_rng(random_state)
    n = x.size

    # Number of whole blocks needed to cover the window; the tail is trimmed.
    n_blocks = -(-n_draws // block)  # ceil
    offsets = np.arange(block)

    # Chunk over replications so peak memory stays bounded regardless of
    # n_reps * n_draws. Drawing per chunk from the same rng yields the same
    # stream as one big draw, so results are reproducible across chunk sizes.
    chunk = max(1, min(n_reps, 4_000_000 // (n_blocks * block)))

    out = np.empty(n_reps, dtype=float)
    for lo in range(0, n_reps, chunk):
        m = min(chunk, n_reps - lo)
        starts = rng.integers(n, size=(m, n_blocks), endpoint=False)
        if block == 1:
            # Fast path: identical draw to starts, and identical RNG stream to
            # the per-replication loop this function replaced.
            idx = starts
        else:
            idx = (starts[:, :, None] + offsets) % n
            idx = idx.reshape(m, n_blocks * block)[:, :n_draws]

        cumsum = np.cumsum(x[idx], axis=1)
        # Prepend a 0.0 peak so a path that never makes a new high is still
        # measured from the start.
        peaks = np.maximum.accumulate(
            np.concatenate([np.zeros((m, 1)), cumsum], axis=1), axis=1
        )[:, 1:]
        out[lo : lo + m] = (peaks - cumsum).max(axis=1)

    return out
