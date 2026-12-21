import warnings

import numpy as np
import pandas as pd


def cagr(ts: pd.Series, kind: str = "equity") -> float:
    """
    Compound annual growth rate over the full series date range.

    Parameters
    ----------
    ts : pd.Series
        Time series with a DatetimeIndex.
    kind : str, default "equity"
        Interpretation of `ts`. One of:
        - "equity"      – price/equity curve
        - "returns"     – simple returns (e.g. 0.01 for +1%)
        - "log_returns" – continuously compounded returns

    Returns
    -------
    float
        CAGR as a decimal (e.g. 0.08 for +8% per year). NaN when there are
        fewer than 2 points, the dates span less than a day, or the final
        value is not positive relative to the first.

    Notes
    -----
    Growth is measured from the first timestamp to the last. For return
    series the first return is earned before the first timestamp, so it lies
    outside that span and is excluded. A returns series aligned with its
    equity curve (``equity.pct_change().fillna(0)``) therefore gives the same
    CAGR as the curve.
    """
    if kind not in ("equity", "returns", "log_returns"):
        raise ValueError(f"kind must be 'equity', 'returns', or 'log_returns', got {kind!r}")
    if len(ts) < 2:
        return np.nan

    if kind == "returns":
        ts = ts.add(1).cumprod()
    elif kind == "log_returns":
        ts = np.exp(ts.cumsum())

    years = (ts.index[-1] - ts.index[0]).days / 365.0
    growth = ts.iloc[-1] / ts.iloc[0]
    if years <= 0 or not growth > 0:
        return np.nan

    return growth ** (1 / years) - 1


def returns_by_period(equity: pd.Series, period: str) -> pd.Series:
    """
    Resample an equity curve to the given period and return period-over-period returns.

    Parameters
    ----------
    equity : pd.Series
        Equity curve with a DatetimeIndex.
    period : str
        Pandas offset alias (e.g. "ME" for month-end, "YE" for year-end).

    Returns
    -------
    pd.Series
        Period returns as decimals with a DatetimeIndex at period boundaries.
        Empty for empty input. NaN values in `equity` are ignored, and periods
        without observations (weekends for "D", a month with no data for
        "ME") are skipped: the next return spans the gap.
    """
    equity = equity.dropna()
    if equity.empty:
        return equity.astype(float)
    resampled = equity.resample(period).last().dropna()
    if equity.index[0] < resampled.index[0]:
        resampled = pd.concat([equity.iloc[:1], resampled])
    return resampled.pct_change().dropna()


def returns_table(equity: pd.Series) -> pd.DataFrame:
    """
    Build a year × month returns matrix with a full-year return column.

    Parameters
    ----------
    equity : pd.Series
        Equity curve with a DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        Rows are years, columns 1–12 are monthly returns, "Year" column holds
        the annual return. All values are decimals.
    """
    by_year = returns_by_period(equity, period="YE")
    by_year = pd.DataFrame({"Year": by_year.to_numpy()}, index=by_year.index.year)

    # Build from values so the series name cannot collide with "Year"/"Month".
    by_month = returns_by_period(equity, "ME")
    by_month = pd.DataFrame(
        {
            "ret": by_month.to_numpy(),
            "Year": by_month.index.year,
            "Month": by_month.index.month,
        }
    ).pivot(index="Year", columns="Month", values="ret")

    return pd.merge(by_month, by_year, left_index=True, right_index=True)


_PERIODS_PER_YEAR = {
    "D": 252,
    "B": 252,
    "W": 52,
    "ME": 12,
    "QE": 4,
    "YE": 1,
}


def sharpe_ratio(equity: pd.Series, risk_free_rate: float = 0.0, period: str = "ME") -> float:
    """
    Annualized Sharpe ratio computed from period returns.

    Resamples to the given period, then annualizes using the corresponding
    number of periods per year. Uses population std (ddof=0).

    Parameters
    ----------
    equity : pd.Series
        Equity curve with a DatetimeIndex.
    risk_free_rate : float, default 0.0
        Annual risk-free rate as a decimal (e.g. 0.04 for 4%).
        Converted to per-period as risk_free_rate / periods_per_year.
    period : str, default "ME"
        Pandas offset alias to resample to before computing returns. One of
        "D"/"B" (252/yr), "W" (52/yr), "ME" (12/yr), "QE" (4/yr), "YE"
        (1/yr). The aliases "M", "Q", "Y" and "A" were removed in pandas 3.

    Returns
    -------
    float
        Annualized Sharpe ratio. Returns NaN if std of period returns is zero.

    Warns
    -----
    UserWarning
        When fewer than one year's worth of observations is available — the
        estimate is unreliable. Aim for 3+ years for a meaningful result.
    """
    periods_per_year = _PERIODS_PER_YEAR.get(period)
    if periods_per_year is None:
        raise ValueError(
            f"Unsupported period {period!r} for annualization. "
            f"Supported: {sorted(_PERIODS_PER_YEAR)}"
        )

    returns = returns_by_period(equity, period)
    if len(returns) < periods_per_year:
        warnings.warn(
            f"Sharpe ratio computed from only {len(returns)} {period!r}-period "
            "observations (< 1 year) — estimate is unreliable. Aim for 3+ years.",
            UserWarning,
            stacklevel=2,
        )
    rf_period = risk_free_rate / periods_per_year
    avg_excess = (returns - rf_period).mean()
    std_period = returns.std(ddof=0)
    if std_period == 0:
        return np.nan
    return (avg_excess * periods_per_year) / (std_period * np.sqrt(periods_per_year))


def profit_factor(x: np.ndarray | pd.Series) -> float:
    """
    Profit factor: sum of gains divided by sum of losses on individual bar returns.

    Computed at bar level (not pooled by trade), which is the most reliable
    and consistent estimator of this metric. Bars with no position should be
    excluded by the caller before passing in.

    Parameters
    ----------
    x : np.ndarray or pd.Series
        Log returns for each bar where a position is held.

    Returns
    -------
    float
        Ratio of total gains to total losses. Returns np.inf when there are
        gains but no losses, np.nan when the input is empty or has neither
        gains nor losses (e.g. all zeros).

    Warns
    -----
    UserWarning
        When fewer than 100 observations are provided — the estimate becomes
        unstable at small sample sizes.
    """
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan
    if len(x) < 100:
        warnings.warn(
            f"profit_factor computed from only {len(x)} observations — "
            "fewer than 100 bars makes the estimate unstable.",
            UserWarning,
            stacklevel=2,
        )
    wins = x[x > 0].sum()
    losses = x[x < 0].sum()
    if losses == 0:
        return np.inf if wins > 0 else np.nan
    return wins / abs(losses)
