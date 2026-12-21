import numpy as np
import pandas as pd


def max_drawdown(ts: pd.Series, kind: str = "equity") -> float:
    """
    Maximum peak-to-trough drawdown over the full series.

    Parameters
    ----------
    ts : pd.Series
        Time series. The index is not used, so any index works.
    kind : str, default "equity"
        Interpretation of `ts`: "equity", "returns", or "log_returns".

    Returns
    -------
    float
        Max drawdown as a positive fraction (e.g. 0.25 = 25% drawdown).

    Raises
    ------
    ValueError
        If an equity curve's first non-NaN value is not positive.

    Notes
    -----
    For return series the equity curve starts at 1.0 one bar before the first
    return, so a loss on the first bar counts as a drawdown (as in
    `top_drawdowns`).
    """
    if len(ts) < 2:
        return np.nan
    dd = _to_drawdown_series(ts, kind)
    return float(abs(dd.min()))


def avg_drawdown(ts: pd.Series, kind: str = "equity") -> float:
    """
    Average drawdown, excluding periods when the series is at a new high.

    Parameters
    ----------
    ts : pd.Series
        Time series. The index is not used, so any index works.
    kind : str, default "equity"
        Interpretation of `ts`: "equity", "returns", or "log_returns".

    Returns
    -------
    float
        Mean drawdown as a negative fraction (e.g. -0.05 = 5% avg drawdown).
        Returns NaN if the series never draws down.

    Raises
    ------
    ValueError
        If an equity curve's first non-NaN value is not positive.

    Notes
    -----
    For return series the equity curve starts at 1.0 one bar before the first
    return, so a loss on the first bar counts as a drawdown (as in
    `top_drawdowns`).
    """
    if len(ts) < 2:
        return np.nan
    dd = _to_drawdown_series(ts, kind)
    underwater = dd[dd < 0]
    if underwater.empty:
        return np.nan
    return float(underwater.mean())


def top_drawdowns(ts: pd.Series, kind: str = "equity", n: int = 5, sort_by: str = "depth") -> pd.DataFrame:
    """
    Table of the N worst drawdowns.

    Parameters
    ----------
    ts : pd.Series
        Time series with a DatetimeIndex.
    kind : str, default "equity"
        Interpretation of `ts`: "equity", "returns", or "log_returns".
    n : int, default 5
        Number of drawdowns to return.
    sort_by : str, default "depth"
        "depth" sorts by max drawdown (deepest first).
        "duration" sorts by calendar days (longest first).

    Returns
    -------
    pd.DataFrame
        Columns: start, valley, end, days, max_drawdown.
        - start        : drawdown start date
        - valley       : date of the trough
        - end          : first recovery date, or last date if still underwater
        - days         : calendar days from start to end
        - max_drawdown : peak-to-trough decline as a percentage (negative)

        Empty when the series never draws down or is empty. For return series
        the equity curve starts at 1.0 one bar before the first return. NaN
        bars in an equity curve are skipped.

    Raises
    ------
    ValueError
        If an equity curve's first non-NaN value is not positive.
    """
    if sort_by not in ("depth", "duration"):
        raise ValueError(f"sort_by must be 'depth' or 'duration', got {sort_by!r}")

    dd_series = _to_drawdown_series(ts, kind)
    details = _drawdown_details(dd_series)

    if sort_by == "duration":
        details = details.sort_values("days", ascending=False)
    else:
        details = details.sort_values("max_drawdown")

    return details.head(n).reset_index(drop=True)


def _to_equity(ts: pd.Series, kind: str, base: float = 1.0) -> pd.Series:
    """Normalize any series type to an equity curve starting at `base`.

    An equity curve is scaled by its first non-NaN value, which must be
    positive (ValueError otherwise). An all-NaN curve stays all NaN.
    """
    if kind == "equity":
        valid = ts.dropna()
        if valid.empty:
            return ts.astype(float)
        start = valid.iloc[0]
        if not start > 0:
            raise ValueError(f"equity must start at a positive value, got {start}")
        return ts * (base / start)
    r = ts.fillna(0).replace([np.inf, -np.inf], float("nan"))
    if kind == "returns":
        return base * r.add(1).cumprod()
    if kind == "log_returns":
        return base * np.exp(r.cumsum())
    raise ValueError(f"kind must be 'equity', 'returns', or 'log_returns', got {kind!r}")


def _to_drawdown_series(ts: pd.Series, kind: str = "equity") -> pd.Series:
    """Convert a series to a drawdown series (0 at highs, negative when underwater)."""
    if len(ts) == 0:
        return pd.Series([], dtype=float, index=ts.index)

    equity = _to_equity(ts, kind, base=1.0)

    # The curve starts at 1.0 one bar before the first value, so an initial
    # loss counts as a drawdown from bar one. Flooring the running peak at 1.0
    # does that without adding a row, so any index type works.
    peak = equity.cummax().clip(lower=1.0)
    dd = equity / peak - 1.0
    return dd.replace([np.inf, -np.inf, -0.0], 0.0)


def _drawdown_details(drawdown: pd.Series) -> pd.DataFrame:
    """Return one row per drawdown period with start/valley/end/days/max_drawdown.

    NaN bars (gaps in an equity curve) are skipped, so a gap is neither a
    drawdown nor the end of one.
    """
    empty = pd.DataFrame(columns=["start", "valley", "end", "days", "max_drawdown"])

    drawdown = drawdown.dropna()
    no_dd = drawdown == 0
    starts = list((~no_dd & no_dd.shift(1, fill_value=True))[lambda s: s].index)
    # Recovery dates: first bar back at peak (no second shift — keeps the actual recovery date).
    ends = list((no_dd & (~no_dd).shift(1, fill_value=False))[lambda s: s].index)

    if not starts:
        return empty

    if ends and starts[0] > ends[0]:
        starts.insert(0, drawdown.index[0])

    if not ends or starts[-1] > ends[-1]:
        ends.append(drawdown.index[-1])

    rows = []
    for start, end in zip(starts, ends):
        dd = drawdown[start:end]
        rows.append((start, dd.idxmin(), end, (end - start).days, dd.min() * 100))

    df = pd.DataFrame(rows, columns=["start", "valley", "end", "days", "max_drawdown"])
    df["days"] = df["days"].astype(int)
    df["max_drawdown"] = df["max_drawdown"].astype(float)
    return df
