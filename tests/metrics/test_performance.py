import warnings

import numpy as np
import pandas as pd
import pytest

from qkit.metrics.performance import (
    cagr,
    profit_factor,
    returns_by_period,
    returns_table,
    sharpe_ratio,
)


# ---------------------------------------------------------------------------
# cagr
# ---------------------------------------------------------------------------

def test_cagr_empty_input_is_nan():
    assert np.isnan(cagr(pd.Series([], dtype=float)))


def test_cagr_equity_doubling_over_one_year():
    dates = [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-01-01")]
    ts = pd.Series([100.0, 200.0], index=dates)
    assert cagr(ts) == pytest.approx(1.0)


def test_cagr_returns_kind_matches_equity_kind():
    dates = [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-01-01")]
    ts = pd.Series([0.0, 1.0], index=dates)
    assert cagr(ts, kind="returns") == pytest.approx(1.0)


def test_cagr_log_returns_kind_matches_equity_kind():
    dates = [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-01-01")]
    ts = pd.Series([0.0, np.log(2.0)], index=dates)
    assert cagr(ts, kind="log_returns") == pytest.approx(1.0)


def test_cagr_single_point_is_nan():
    ts = pd.Series([100.0], index=[pd.Timestamp("2021-01-01")])
    assert np.isnan(cagr(ts))


def test_cagr_zero_span_is_nan():
    day = pd.Timestamp("2021-01-01")
    assert np.isnan(cagr(pd.Series([100.0, 110.0], index=[day, day])))


def test_cagr_non_positive_growth_is_nan():
    dates = [pd.Timestamp("2021-01-01"), pd.Timestamp("2023-01-01")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(cagr(pd.Series([100.0, -50.0], index=dates)))
        assert np.isnan(cagr(pd.Series([0.0, -1.5], index=dates), kind="returns"))


def test_cagr_returns_excludes_first_return():
    # The first return is earned before the first timestamp: outside the span.
    dates = pd.date_range("2021-01-01", periods=3, freq="365D")
    ts = pd.Series([0.5, 0.0, 0.0], index=dates)
    assert cagr(ts, kind="returns") == pytest.approx(0.0)


def test_cagr_invalid_kind_raises():
    dates = [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-01-01")]
    ts = pd.Series([100.0, 200.0], index=dates)
    with pytest.raises(ValueError, match="kind must be"):
        cagr(ts, kind="bogus")


# ---------------------------------------------------------------------------
# returns_by_period
# ---------------------------------------------------------------------------

def test_returns_by_period_monthly_reference():
    dates = pd.date_range("2021-01-01", "2021-03-31", freq="D")
    equity = pd.Series(np.arange(1, len(dates) + 1, dtype=float), index=dates)

    monthly = returns_by_period(equity, "ME")

    expected = pd.Series(
        [30.0, 28 / 31, 31 / 59],
        index=pd.DatetimeIndex(["2021-01-31", "2021-02-28", "2021-03-31"]),
    )
    pd.testing.assert_series_equal(monthly, expected, check_freq=False)


# ---------------------------------------------------------------------------
# returns_table
# ---------------------------------------------------------------------------

def test_returns_table_consistent_with_returns_by_period():
    dates = pd.date_range("2020-01-01", "2021-12-31", freq="D")
    equity = pd.Series(np.arange(1, len(dates) + 1, dtype=float), index=dates, name="equity")

    table = returns_table(equity)

    assert set(table.columns) >= {*range(1, 13), "Year"}

    expected_yearly = returns_by_period(equity, "YE")
    for ts, val in expected_yearly.items():
        assert table.loc[ts.year, "Year"] == pytest.approx(val)

    expected_monthly = returns_by_period(equity, "ME")
    for ts, val in expected_monthly.items():
        assert table.loc[ts.year, ts.month] == pytest.approx(val)


# ---------------------------------------------------------------------------
# sharpe_ratio
# ---------------------------------------------------------------------------

def test_sharpe_ratio_monthly_matches_manual_calc():
    rng = np.array([0.01, 0.02] * 6 + [0.01])  # 13 monthly returns
    equity_vals = np.concatenate(([100.0], 100.0 * np.cumprod(1 + rng)))
    dates = pd.date_range("2021-01-31", periods=len(equity_vals), freq="ME")
    equity = pd.Series(equity_vals, index=dates)

    expected = (rng.mean() * 12) / (rng.std(ddof=0) * np.sqrt(12))
    assert sharpe_ratio(equity) == pytest.approx(expected)


def test_sharpe_ratio_quarterly_matches_manual_calc():
    rng = np.array([0.02, -0.01, 0.03, 0.01] * 3 + [0.02])  # 13 quarterly returns
    equity_vals = np.concatenate(([100.0], 100.0 * np.cumprod(1 + rng)))
    dates = pd.date_range("2021-03-31", periods=len(equity_vals), freq="QE")
    equity = pd.Series(equity_vals, index=dates)

    expected = (rng.mean() * 4) / (rng.std(ddof=0) * np.sqrt(4))
    assert sharpe_ratio(equity, period="QE") == pytest.approx(expected)


def test_sharpe_ratio_zero_std_is_nan():
    dates = pd.date_range("2021-01-31", periods=14, freq="ME")
    equity = pd.Series(100.0, index=dates, dtype=float)
    assert np.isnan(sharpe_ratio(equity))


def test_sharpe_ratio_warns_below_one_year():
    dates = pd.date_range("2021-01-31", periods=6, freq="ME")
    equity = pd.Series(100.0 * (1.01 ** np.arange(6)), index=dates)
    with pytest.warns(UserWarning, match="estimate is unreliable"):
        sharpe_ratio(equity)


def test_sharpe_ratio_invalid_period_raises():
    dates = pd.date_range("2021-01-31", periods=14, freq="ME")
    equity = pd.Series(100.0 * (1.01 ** np.arange(14)), index=dates)
    # "M", "Q", "Y" and "A" were removed in pandas 3.
    for period in ("bogus", "M", "Q", "Y", "A"):
        with pytest.raises(ValueError, match="Unsupported period"):
            sharpe_ratio(equity, period=period)


# ---------------------------------------------------------------------------
# profit_factor
# ---------------------------------------------------------------------------

def _series(n_wins, win_size, n_losses, loss_size):
    return np.array([win_size] * n_wins + [-loss_size] * n_losses)


def test_profit_factor_basic_ratio():
    x = _series(n_wins=60, win_size=2.0, n_losses=60, loss_size=1.0)
    assert profit_factor(x) == pytest.approx(2.0)


def test_profit_factor_empty_input():
    assert np.isnan(profit_factor(np.array([])))


def test_profit_factor_no_losses_is_inf():
    x = np.full(120, 1.0)
    assert profit_factor(x) == np.inf


@pytest.mark.parametrize("x", [np.zeros(120), np.full(120, np.nan)])
def test_profit_factor_no_gains_and_no_losses_is_nan(x):
    assert np.isnan(profit_factor(x))


def test_profit_factor_warns_below_100_observations():
    x = _series(n_wins=10, win_size=1.0, n_losses=10, loss_size=1.0)
    with pytest.warns(UserWarning, match="fewer than 100"):
        profit_factor(x)


def test_profit_factor_accepts_series():
    x = pd.Series(_series(n_wins=60, win_size=1.0, n_losses=60, loss_size=2.0))
    assert profit_factor(x) == pytest.approx(0.5)


def test_returns_by_period_empty_is_empty():
    empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
    assert returns_by_period(empty, "ME").empty


@pytest.mark.parametrize("name", ["Year", "Month", None])
def test_returns_table_independent_of_series_name(name):
    dates = pd.date_range("2020-01-01", "2021-12-31", freq="D")
    equity = pd.Series(np.arange(1, len(dates) + 1, dtype=float), index=dates, name="equity")
    pd.testing.assert_frame_equal(returns_table(equity.rename(name)), returns_table(equity))


# ---------------------------------------------------------------------------
# returns_by_period: gaps in the calendar
# ---------------------------------------------------------------------------

def _business_day_equity(n=300, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=index)


def test_returns_by_period_daily_skips_weekends():
    # pandas 3 dropped every Monday (return from an empty Sunday bin); pandas 2.2
    # padded the weekends as zero returns.
    equity = _business_day_equity()
    pd.testing.assert_series_equal(
        returns_by_period(equity, "D"), equity.pct_change().dropna(), check_freq=False
    )


def test_sharpe_ratio_daily_matches_business_day():
    equity = _business_day_equity()
    assert sharpe_ratio(equity, period="D") == pytest.approx(sharpe_ratio(equity, period="B"))


def test_returns_by_period_month_gap_spans_gap():
    equity = _business_day_equity()
    gapped = equity.drop(equity.loc["2020-03"].index)
    out = returns_by_period(gapped, "ME")
    assert pd.Timestamp("2020-03-31") not in out.index
    feb_end, apr_end = equity.loc["2020-02"].iloc[-1], equity.loc["2020-04"].iloc[-1]
    assert out.loc["2020-04-30"] == pytest.approx(apr_end / feb_end - 1)


def test_returns_by_period_ignores_nan_values():
    equity = _business_day_equity()
    holed = equity.copy()
    holed.iloc[[0, 50, 51]] = np.nan
    pd.testing.assert_series_equal(
        returns_by_period(holed, "ME"), returns_by_period(equity.drop(equity.index[[0, 50, 51]]), "ME")
    )
