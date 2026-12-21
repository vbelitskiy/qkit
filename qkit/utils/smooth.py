import numpy as np
from scipy.signal import lfilter


def ema(values: np.ndarray, alpha: float) -> np.ndarray:
    """1-D EMA initialized at `values[0]`: y[t] = alpha * x[t] + (1 - alpha) * y[t-1]."""
    n = len(values)
    if n <= 1:
        return values.copy()
    decay = 1.0 - alpha
    out = np.empty(n, dtype=float)
    out[0] = values[0]
    out[1:], _ = lfilter([alpha], [1.0, -decay], values[1:], zi=np.array([decay * values[0]]))
    return out
