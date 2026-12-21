import numpy as np


def legendre_3(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    First three discrete orthonormal Legendre polynomial coefficient vectors over
    `n` equally spaced points on [-1, 1]. (LEGENDRE.CPP), used by the
    Linear/Quadratic/Cubic Trend indicators.

    Parameters
    ----------
    n : int
        Number of points (the trend lookback window length).

    Returns
    -------
    tuple of np.ndarray
        `(c1, c2, c3)`, each of length `n` and unit L2 norm. `c2` is mean-centered;
        `c3` is mean-centered and orthogonal to `c1`.

    Notes
    -----
    For `n < 4`, `c3` is degenerate: `c1` and `c3` are linearly dependent (both odd,
    `c3 ~ c1` for `n == 3`), so removing `c1`'s projection leaves only rounding
    residue. Normalizing that residue does not give `NaN`: for `n == 3` it returns
    a unit vector equal to `c1`, so a cubic fit would silently repeat the linear
    one. Likewise `c2` is undefined (`NaN`) for `n < 3` and `c1` for `n < 2`. The
    Trend indicators therefore require `lookback >= 2, 3, 4` for linear, quadratic
    and cubic. The C++ source (`LEGENDRE.CPP`) has the same degeneracy.
    """
    # Degenerate vectors for small n are documented above; callers that need
    # only the lower-order vectors should not see a 0/0 warning for them.
    with np.errstate(invalid="ignore", divide="ignore"):
        c1 = 2.0 * np.arange(n) / (n - 1.0) - 1.0
        c1 /= np.sqrt(np.sum(c1**2))

        c2 = c1**2
        c2 -= np.mean(c2)
        c2 /= np.sqrt(np.sum(c2**2))

        c3 = c1**3
        c3 -= np.mean(c3)
        c3 /= np.sqrt(np.sum(c3**2))
        c3 -= np.dot(c1, c3) * c1
        c3 /= np.sqrt(np.sum(c3**2))

    return c1, c2, c3
