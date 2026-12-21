import numpy as np
import pandas as pd
import pytest

from qkit.metrics.drawdowns import avg_drawdown, max_drawdown, top_drawdowns


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def _equity(values):
    dates = pd.date_range("2021-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=dates, dtype=float)


# ---------------------------------------------------------------------------
# max_drawdown / avg_drawdown
# ---------------------------------------------------------------------------

def test_max_drawdown_too_short_is_nan():
    assert np.isnan(max_drawdown(_equity([100.0])))


def test_avg_drawdown_too_short_is_nan():
    assert np.isnan(avg_drawdown(_equity([100.0])))


def test_max_drawdown_basic_equity():
    equity = _equity([100, 120, 90, 110, 80, 130])
    assert max_drawdown(equity) == pytest.approx(1 / 3)


def test_avg_drawdown_basic_equity():
    equity = _equity([100, 120, 90, 110, 80, 130])
    assert avg_drawdown(equity) == pytest.approx(-2 / 9)


def test_avg_drawdown_no_drawdown_is_nan():
    equity = _equity([100, 110, 120, 130])
    assert np.isnan(avg_drawdown(equity))


def test_max_drawdown_returns_kind_matches_equity_kind():
    equity = _equity([100, 120, 90, 110, 80, 130])
    rets = equity.pct_change().dropna()
    # Reindex so the "returns" series still starts at the original first date.
    rets.index = equity.index[1:]
    assert max_drawdown(rets, kind="returns") == pytest.approx(max_drawdown(equity))


def test_first_bar_loss_counts_for_return_series():
    rets = _equity([-0.5, 0.1])
    assert max_drawdown(rets, kind="returns") == pytest.approx(0.5)
    assert avg_drawdown(rets, kind="returns") == pytest.approx((-0.5 - 0.45) / 2)
    assert top_drawdowns(rets, kind="returns")["max_drawdown"].iloc[0] == pytest.approx(-50.0)


@pytest.mark.parametrize("kind", ["returns", "log_returns"])
def test_max_drawdown_agrees_with_top_drawdowns(kind):
    rng = np.random.default_rng(0)
    rets = _equity(rng.normal(0, 0.02, 300))
    deepest = top_drawdowns(rets, kind=kind)["max_drawdown"].min()
    assert max_drawdown(rets, kind=kind) == pytest.approx(-deepest / 100)


# ---------------------------------------------------------------------------
# top_drawdowns
# ---------------------------------------------------------------------------

def test_top_drawdowns_invalid_sort_by_raises():
    equity = _equity([100, 90, 100])
    with pytest.raises(ValueError, match="sort_by must be"):
        top_drawdowns(equity, sort_by="bogus")


def test_top_drawdowns_depth_and_duration_ordering():
    # dd1: days 2-5, depth -10%, duration 3 days
    # dd2: days 7-8, depth -30%, duration 1 day
    equity = _equity([100, 95, 90, 95, 100, 100, 70, 100, 100])

    by_depth = top_drawdowns(equity, sort_by="depth")
    assert len(by_depth) == 2
    assert by_depth.loc[0, "max_drawdown"] == pytest.approx(-30.0)
    assert by_depth.loc[0, "days"] == 1
    assert by_depth.loc[1, "max_drawdown"] == pytest.approx(-10.0)
    assert by_depth.loc[1, "days"] == 3

    by_duration = top_drawdowns(equity, sort_by="duration")
    assert by_duration.loc[0, "days"] == 3
    assert by_duration.loc[0, "max_drawdown"] == pytest.approx(-10.0)
    assert by_duration.loc[1, "days"] == 1
    assert by_duration.loc[1, "max_drawdown"] == pytest.approx(-30.0)


def test_top_drawdowns_n_truncates():
    equity = _equity([100, 95, 90, 95, 100, 100, 70, 100, 100])
    assert len(top_drawdowns(equity, n=1)) == 1


def test_top_drawdowns_columns_and_dtypes():
    equity = _equity([100, 95, 90, 95, 100, 100, 70, 100, 100])
    table = top_drawdowns(equity)
    assert list(table.columns) == ["start", "valley", "end", "days", "max_drawdown"]
    assert table["days"].dtype == np.int64
    assert table["max_drawdown"].dtype == np.float64


@pytest.mark.parametrize("kind", ["equity", "returns", "log_returns"])
def test_top_drawdowns_empty_input_is_empty(kind):
    empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
    assert top_drawdowns(empty, kind=kind).empty


# ---------------------------------------------------------------------------
# index types, NaN gaps and the starting value
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("index", [None, [10, 20, 30]])
def test_max_avg_drawdown_without_datetime_index(index):
    # The phantom start row used date arithmetic and broke non-datetime indexes.
    plain = pd.Series([100.0, 80.0, 90.0], index=index)
    dated = _equity([100.0, 80.0, 90.0])
    assert max_drawdown(plain) == pytest.approx(max_drawdown(dated))
    assert avg_drawdown(plain) == pytest.approx(avg_drawdown(dated))


def test_first_bar_loss_without_datetime_index():
    assert max_drawdown(pd.Series([-0.5, 0.1]), kind="returns") == pytest.approx(0.5)


def test_top_drawdowns_skips_nan_gap():
    assert top_drawdowns(_equity([100.0, np.nan, np.nan, 105.0])).empty


def test_top_drawdowns_nan_inside_drawdown():
    equity = _equity([100.0, 90.0, np.nan, 95.0, 101.0])
    table = top_drawdowns(equity)
    assert len(table) == 1
    row = table.iloc[0]
    assert row["start"] == equity.index[1]
    assert row["valley"] == equity.index[1]
    assert row["end"] == equity.index[4]
    assert row["max_drawdown"] == pytest.approx(-10.0)


def test_leading_nan_equity_uses_first_valid_value():
    equity = _equity([np.nan, 100.0, 80.0, 90.0])
    assert max_drawdown(equity) == pytest.approx(0.2)
    assert top_drawdowns(equity).iloc[0]["max_drawdown"] == pytest.approx(-20.0)


@pytest.mark.parametrize("start", [0.0, -100.0])
def test_equity_must_start_positive(start):
    equity = _equity([start, 50.0, 40.0])
    for func in (max_drawdown, avg_drawdown, top_drawdowns):
        with pytest.raises(ValueError, match="must start at a positive value"):
            func(equity)
