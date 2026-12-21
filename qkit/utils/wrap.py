import numpy as np
import pandas as pd


def to_series(x: pd.Series | np.ndarray) -> pd.Series:
    """Return `x` as a `pd.Series`, giving ndarrays a default `RangeIndex`."""
    if isinstance(x, pd.Series):
        return x
    return pd.Series(np.asarray(x, dtype=float))


def match_input(values: np.ndarray, like: pd.Series | np.ndarray) -> pd.Series | np.ndarray:
    """Wrap `values` to match the type of `like`: `pd.Series` (with `like`'s index)
    if `like` is a `pd.Series`, else a plain `np.ndarray`."""
    if isinstance(like, pd.Series):
        return pd.Series(values, index=like.index)
    return values


def valid_positions(values: np.ndarray) -> np.ndarray:
    """Positions of the finite (non-NaN, non-inf) entries of `values`.

    A symbol taken out of a wide panel carries NaN on every date it did not trade
    (not yet listed, delisted, halted). Indicators built on bar-to-bar diffs or
    recursive smoothing propagate a single NaN through the rest of the output, so
    such a series would otherwise come back all-NaN. Pair with `scatter_valid` to
    run the core on the symbol's actual bars and realign the result.
    """
    return np.flatnonzero(np.isfinite(values))


def scatter_valid(compact: np.ndarray, positions: np.ndarray, n: int) -> np.ndarray:
    """Place `compact` back at `positions` within a length-`n` array of NaN."""
    out = np.full(n, np.nan)
    out[positions] = compact
    return out
