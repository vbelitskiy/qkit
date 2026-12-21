import numpy as np
import pandas as pd
import pytest

from qkit.algos.permutation import (
    _best_threshold_pfs,
    _threshold_frame,
    bar_permute,
    drawdown_fractile,
    max_log_drawdown,
    mcpt,
    mcpt_threshold,
    p_value,
    price_permute,
    session_permute,
)
from qkit.algos.selection import _opt_threshold, opt_threshold


@pytest.fixture
def price_df():
    dates = pd.date_range(start="2020-01-01", periods=10)
    return pd.DataFrame(
        data={
            "a": [10.0, 9, 8, 10, 11, 12, 10, 7, 9, 11],
            "b": [100.0, 102, 98, 95, 97, 99, 103, 105, 102, 108],
        },
        index=dates,
    )


def test_price_permute_preserves_endpoints_and_columns(price_df):
    permuted = price_permute(price_df, n=1)

    assert all(price_df.columns.values == permuted.columns)
    assert all(price_df.iloc[0] == permuted.iloc[0])
    assert all(price_df.iloc[-1] == permuted.iloc[-1])


def test_price_permute_series_single_and_multi(price_df):
    s = price_df["a"]

    single = price_permute(s, n=1)
    assert s.name == single.columns[0]
    assert single.shape[1] == 1

    multi = price_permute(s, n=3)
    assert multi.shape[1] == 3
    assert multi.columns.dtype == int


def test_price_permute_multimarket_multiindex(price_df):
    permuted = price_permute(price_df, n=3, random_state=0)

    assert permuted.shape[1] == price_df.shape[1] * 3
    assert isinstance(permuted.columns, pd.MultiIndex)
    assert permuted.columns.get_level_values(0).dtype == int


@pytest.mark.parametrize("random_state", [0, 42])
def test_price_permute_deterministic_with_random_state(price_df, random_state):
    a = price_permute(price_df, n=2, random_state=random_state)
    b = price_permute(price_df, n=2, random_state=random_state)
    pd.testing.assert_frame_equal(a, b)


@pytest.fixture
def ohlc_bars():
    dates = pd.date_range(start="2020-01-01", periods=8)
    rng = np.random.default_rng(0)
    opens = 100 + np.cumsum(rng.normal(0, 0.5, size=8))
    closes = opens + rng.normal(0, 0.2, size=8)
    highs = np.maximum(opens, closes) + rng.uniform(0, 0.1, size=8)
    lows = np.minimum(opens, closes) - rng.uniform(0, 0.1, size=8)

    columns = pd.MultiIndex.from_product([["AAA"], ["Open", "High", "Low", "Close"]])
    return pd.DataFrame(
        np.column_stack([opens, highs, lows, closes]), index=dates, columns=columns
    )


def test_bar_permute_preserves_basis_and_final_close(ohlc_bars):
    permuted = bar_permute(ohlc_bars, random_state=0)

    assert permuted.shape == ohlc_bars.shape
    # basis row (0) is untouched (column order may differ: bar_permute sorts columns)
    pd.testing.assert_series_equal(
        permuted.iloc[0].sort_index(), ohlc_bars.iloc[0].sort_index()
    )
    # the cumulative change from basis to last bar's close is preserved
    assert permuted[("AAA", "Close")].iloc[-1] == pytest.approx(
        ohlc_bars[("AAA", "Close")].iloc[-1]
    )


@pytest.mark.parametrize("random_state", [0, 42])
def test_bar_permute_deterministic_with_random_state(ohlc_bars, random_state):
    a = bar_permute(ohlc_bars, random_state=random_state)
    b = bar_permute(ohlc_bars, random_state=random_state)
    pd.testing.assert_frame_equal(a, b)


def test_bar_permute_multiple_reps(ohlc_bars):
    permuted = bar_permute(ohlc_bars, n=3, random_state=0)
    assert permuted.shape[1] == ohlc_bars.shape[1] * 3
    assert permuted.columns.names == ["rep", "ticker", "field"]


def test_p_value_formula():
    x = pd.Series([1, 2, 3, 4, 5])
    assert p_value(x, threshold=3) == pytest.approx(4 / 6)


def test_p_value_extremes():
    x = pd.Series([1, 2, 3])
    assert p_value(x, threshold=100) == pytest.approx(1 / 4)
    assert p_value(x, threshold=0) == pytest.approx(4 / 4)


def test_mcpt_returns_sorted_series_of_length_n():
    rets = pd.Series(np.tile([0.01, -0.01], 60))
    positions = pd.Series(np.tile([1, -1, 0, 1], 30))

    result = mcpt(rets, positions, n=10, random_state=0, progress_bar=False)

    assert len(result) == 10
    assert result.name == "pf_permuted"
    assert list(result) == sorted(result)


@pytest.mark.parametrize("random_state", [0, 42])
def test_mcpt_deterministic_with_random_state(random_state):
    rets = pd.Series(np.tile([0.01, -0.01], 60))
    positions = pd.Series(np.tile([1, -1, 0, 1], 30))

    a = mcpt(rets, positions, n=10, random_state=random_state, progress_bar=False)
    b = mcpt(rets, positions, n=10, random_state=random_state, progress_bar=False)

    pd.testing.assert_series_equal(a, b)


# ---------------------------------------------------------------------------
# max_log_drawdown
# ---------------------------------------------------------------------------

def test_max_log_drawdown_reference_value():
    returns = np.array([0.1, -0.3, 0.1, 0.2, -0.5, 0.1])
    assert max_log_drawdown(returns) == pytest.approx(0.5)


def test_max_log_drawdown_no_drawdown_when_monotonic_increase():
    returns = np.array([0.01, 0.02, 0.03])
    assert max_log_drawdown(returns) == pytest.approx(0.0)


def test_max_log_drawdown_pathological_never_makes_new_high():
    returns = np.array([-0.1, -0.1, -0.1])
    assert max_log_drawdown(returns) == pytest.approx(0.3)


def test_max_log_drawdown_as_percentage_matches_eq_4_5():
    dd_log = np.log(1200 / 900)
    returns = np.array([dd_log, -dd_log])
    assert max_log_drawdown(returns, as_percentage=True) == pytest.approx(25.0)


# ---------------------------------------------------------------------------
# drawdown_fractile
# ---------------------------------------------------------------------------

def test_drawdown_fractile_constant_negative_returns_is_deterministic():
    returns = np.full(20, -0.02)
    result = drawdown_fractile(returns, n_trades=5, n_reps=100, fractile=0.9, random_state=0)
    assert result == pytest.approx(0.1)


def test_drawdown_fractile_n_trades_larger_than_returns_is_allowed():
    returns = np.full(5, -0.01)
    result = drawdown_fractile(returns, n_trades=10, n_reps=50, fractile=0.9, random_state=0)
    assert result == pytest.approx(0.1)


@pytest.mark.parametrize("random_state", [0, 42])
def test_drawdown_fractile_deterministic_with_random_state(random_state):
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.01, size=200)

    a = drawdown_fractile(returns, n_trades=20, n_reps=200, fractile=0.9, random_state=random_state)
    b = drawdown_fractile(returns, n_trades=20, n_reps=200, fractile=0.9, random_state=random_state)

    assert a == b


def test_drawdown_fractile_monotonic_in_fractile():
    rng = np.random.default_rng(2)
    returns = rng.normal(0, 0.01, size=200)

    low = drawdown_fractile(returns, n_trades=20, n_reps=500, fractile=0.5, random_state=7)
    high = drawdown_fractile(returns, n_trades=20, n_reps=500, fractile=0.95, random_state=7)

    assert high >= low


@pytest.mark.parametrize("fractile", [0.0, 1.0, -0.1, 1.5])
def test_drawdown_fractile_invalid_fractile_raises(fractile):
    with pytest.raises(ValueError, match="fractile"):
        drawdown_fractile(np.full(10, -0.01), n_trades=5, fractile=fractile)


def test_drawdown_fractile_invalid_n_trades_raises():
    with pytest.raises(ValueError, match="n_trades"):
        drawdown_fractile(np.full(10, -0.01), n_trades=0)


# ---------------------------------------------------------------------------
# mcpt_threshold
# ---------------------------------------------------------------------------

@pytest.fixture
def predictive_data():
    """Signal with real negative correlation to returns (mean-reversion)."""
    rng = np.random.default_rng(42)
    n = 500
    signals = rng.normal(0, 1, n)
    noise = rng.normal(0, 0.5, n)
    rets = -0.3 * signals + noise
    return pd.Series(signals), pd.Series(rets)


@pytest.fixture
def noise_data():
    """Independent signal and returns — no predictive relationship."""
    rng = np.random.default_rng(99)
    n = 500
    return pd.Series(rng.normal(0, 1, n)), pd.Series(rng.normal(0, 0.01, n))


def test_mcpt_threshold_returns_all_expected_keys(predictive_data):
    signals, rets = predictive_data
    result = mcpt_threshold(signals, rets, min_trades=30, n_reps=10,
                            random_state=0, progress_bar=False)
    expected = {
        "pf_all", "rho", "long_thresh", "pf_long", "n_long",
        "short_thresh", "pf_short", "n_short",
        "pval_long", "pval_short", "pval_best",
    }
    assert set(result.keys()) == expected


def test_mcpt_threshold_pvalues_in_unit_interval(predictive_data):
    signals, rets = predictive_data
    result = mcpt_threshold(signals, rets, min_trades=30, n_reps=10,
                            random_state=0, progress_bar=False)
    for key in ("pval_long", "pval_short", "pval_best"):
        assert 0.0 <= result[key] <= 1.0


def test_mcpt_threshold_pval_best_ge_individual(predictive_data):
    signals, rets = predictive_data
    result = mcpt_threshold(signals, rets, min_trades=30, n_reps=50,
                            random_state=0, progress_bar=False)
    assert result["pval_best"] >= max(result["pval_long"], result["pval_short"])


@pytest.mark.parametrize("random_state", [0, 42])
def test_mcpt_threshold_deterministic_with_random_state(predictive_data, random_state):
    signals, rets = predictive_data
    a = mcpt_threshold(signals, rets, min_trades=30, n_reps=50,
                       random_state=random_state, progress_bar=False)
    b = mcpt_threshold(signals, rets, min_trades=30, n_reps=50,
                       random_state=random_state, progress_bar=False)
    for key in a:
        assert a[key] == pytest.approx(b[key])


def test_mcpt_threshold_matches_opt_threshold(predictive_data):
    """Unpermuted results must equal opt_threshold exactly."""
    signals, rets = predictive_data
    result = mcpt_threshold(signals, rets, min_trades=30, n_reps=2,
                            random_state=0, progress_bar=False)
    ref = opt_threshold(signals, rets, min_trades=30)
    for key in ref:
        assert result[key] == pytest.approx(ref[key])


def test_mcpt_threshold_noise_pvalues_not_small(noise_data):
    """Independent signals/returns should rarely produce small p-values."""
    signals, rets = noise_data
    result = mcpt_threshold(signals, rets, min_trades=30, n_reps=200,
                            random_state=0, progress_bar=False)
    assert result["pval_best"] > 0.05


def test_mcpt_threshold_accepts_numpy_arrays(predictive_data):
    signals, rets = predictive_data
    result = mcpt_threshold(signals.to_numpy(), rets.to_numpy(),
                            min_trades=30, n_reps=10, random_state=0,
                            progress_bar=False)
    assert "pval_long" in result


def test_mcpt_threshold_n_reps_too_small_raises():
    with pytest.raises(ValueError, match="n_reps"):
        mcpt_threshold(np.zeros(10), np.zeros(10), n_reps=1)


def test_threshold_scan_matches_opt_threshold_in_both_orientations():
    """The vectorized scan must reproduce _opt_threshold for any return order,
    in either signal orientation, including tied signal values."""
    rng = np.random.default_rng(7)
    n = 120
    signals = np.round(rng.normal(0, 1, n), 1)  # rounding creates ties
    rets = rng.normal(0, 0.01, n)
    for x in (signals, -signals):
        sort_idx, above_idx, below_idx = _threshold_frame(x, min_trades=15)
        perms = np.array([rng.permutation(n) for _ in range(5)])
        best_above, best_below = _best_threshold_pfs(
            rets[perms][:, sort_idx], above_idx, below_idx
        )
        for k, p in enumerate(perms):
            ref = _opt_threshold(x, rets[p], min_trades=15)
            assert best_above[k] == pytest.approx(ref["pf_above"])
            assert best_below[k] == pytest.approx(ref["pf_below"])


def test_mcpt_threshold_calibrated_under_null():
    """Under independence the p-values must be roughly uniform. Holding the
    real-data signal direction fixed across permutations biased them low
    (mean pval_best ~0.33, P(pval_best <= 0.10) ~0.16)."""
    pvals = []
    for t in range(200):
        rng = np.random.default_rng(t)
        res = mcpt_threshold(rng.normal(0, 1, 100), rng.normal(0, 0.01, 100),
                             min_trades=20, n_reps=100, random_state=t,
                             progress_bar=False)
        pvals.append(res["pval_best"])
    pvals = np.array(pvals)
    assert 0.44 < pvals.mean() < 0.60
    assert np.mean(pvals <= 0.10) < 0.13


def test_mcpt_threshold_invariant_to_signal_negation(predictive_data):
    signals, rets = predictive_data
    kw = dict(min_trades=30, n_reps=200, random_state=3, progress_bar=False)
    a = mcpt_threshold(signals, rets, **kw)
    b = mcpt_threshold(-signals, rets, **kw)
    for key in ("pf_long", "pf_short", "pval_long", "pval_short", "pval_best"):
        assert a[key] == pytest.approx(b[key])
    assert a["long_thresh"] == pytest.approx(-b["long_thresh"])


def test_mcpt_threshold_drops_nan_rows(predictive_data):
    signals, rets = predictive_data
    s_nan, r_nan = signals.copy(), rets.copy()
    s_nan.iloc[[3, 50]] = np.nan
    r_nan.iloc[[7]] = np.nan
    keep = s_nan.notna() & r_nan.notna()
    kw = dict(min_trades=30, n_reps=50, random_state=0, progress_bar=False)
    a = mcpt_threshold(s_nan, r_nan, **kw)
    b = mcpt_threshold(signals[keep], rets[keep], **kw)
    for key in a:
        assert a[key] == pytest.approx(b[key])


@pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")
def test_mcpt_threshold_constant_signal_keeps_threshold_sign():
    rng = np.random.default_rng(0)
    res = mcpt_threshold(np.full(100, 5.0), rng.normal(0, 0.01, 100),
                         min_trades=10, n_reps=5, random_state=0, progress_bar=False)
    assert np.isnan(res["rho"])
    assert res["long_thresh"] == 5.0
    assert res["short_thresh"] == 5.0


def test_drawdown_fractile_unchanged_by_bootstrap_refactor():
    """
    drawdown_fractile now delegates to bootstrap_drawdowns; pin it against the
    per-replication loop it used to run so the refactor cannot drift.
    """
    returns = np.random.default_rng(11).normal(0.0, 0.01, size=40)
    n_trades, n_reps, random_state, fractile = 25, 300, 42, 0.9

    rng = np.random.default_rng(random_state)
    dd = np.empty(n_reps)
    for i in range(n_reps):
        idx = rng.integers(returns.size, size=n_trades, endpoint=False)
        dd[i] = max_log_drawdown(returns[idx])
    dd.sort()
    k = min(max(int(np.floor(fractile * (n_reps + 1))) - 1, 0), n_reps - 1)

    assert drawdown_fractile(
        returns, n_trades=n_trades, n_reps=n_reps, fractile=fractile, random_state=random_state
    ) == pytest.approx(dd[k])


@pytest.mark.parametrize("random_state", [0, 42])
def test_session_permute_deterministic_with_random_state(random_state):
    days = pd.date_range("2024-01-02", periods=5, freq="B")
    index = pd.DatetimeIndex([d + pd.Timedelta(minutes=5 * k) for d in days for k in range(12)])
    log_price = pd.Series(np.cumsum(np.random.default_rng(3).normal(0, 0.001, len(index))), index=index)

    a = session_permute(log_price, n=2, random_state=random_state)
    b = session_permute(log_price, n=2, random_state=random_state)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.filterwarnings("ignore:profit_factor computed from only")
def test_mcpt_too_few_distinct_orderings_raises():
    # [1, 0, 0] has only 3 distinct orderings; asking for more used to hang.
    rets = pd.Series([0.01, -0.02, 0.03])
    positions = pd.Series([1, 0, 0])
    assert len(mcpt(rets, positions, n=3, random_state=0, progress_bar=False)) == 3
    with pytest.raises(ValueError, match="distinct orderings"):
        mcpt(rets, positions, n=4, random_state=0, progress_bar=False)
    with pytest.raises(ValueError, match="distinct orderings"):
        mcpt(rets, pd.Series([1, 1, 1]), n=2, random_state=0, progress_bar=False)


@pytest.mark.filterwarnings("ignore:profit_factor computed from only")
def test_mcpt_without_uniqueness_allows_repeats():
    rets = pd.Series([0.01, -0.02, 0.03])
    out = mcpt(rets, pd.Series([1, 1, 1]), n=5, random_state=0,
               progress_bar=False, force_uniqueness=False)
    assert len(out) == 5


def test_max_log_drawdown_empty_is_nan():
    assert np.isnan(max_log_drawdown(np.array([])))


def test_price_permute_invalid_input_raises(price_df):
    with pytest.raises(ValueError, match="n must be >= 1"):
        price_permute(price_df, n=0)
    with pytest.raises(ValueError, match="must not be empty"):
        price_permute(price_df.iloc[:0])


def test_bar_permute_invalid_input_raises(ohlc_bars):
    with pytest.raises(ValueError, match="n must be >= 1"):
        bar_permute(ohlc_bars, n=0)
    with pytest.raises(ValueError, match="at least 2 rows"):
        bar_permute(ohlc_bars.iloc[:1])


def _two_ticker_bars(order):
    """OHLC log bars for tickers A and B with the columns in the given order."""
    rng = np.random.default_rng(1)
    data = {}
    for ticker, base in (("A", 0.0), ("B", 3.0)):
        o = base + np.cumsum(rng.normal(0, 0.01, 8))
        c = o + rng.normal(0, 0.01, 8)
        data[(ticker, "Open")] = o
        data[(ticker, "High")] = np.maximum(o, c) + 0.005
        data[(ticker, "Low")] = np.minimum(o, c) - 0.005
        data[(ticker, "Close")] = c
    bars = pd.DataFrame({col: data[col] for col in order},
                        index=pd.date_range("2020-01-01", periods=8))
    bars.columns = pd.MultiIndex.from_tuples(order)
    return bars


def test_bar_permute_ignores_ticker_column_order():
    # Close lists B before A; before the fix A's close was rebuilt from B's.
    mixed = [("A", "Open"), ("B", "Open"), ("A", "High"), ("B", "High"),
             ("A", "Low"), ("B", "Low"), ("B", "Close"), ("A", "Close")]
    bars = _two_ticker_bars(mixed)
    out = bar_permute(bars, random_state=0)
    expected = bar_permute(bars.sort_index(axis=1), random_state=0)
    pd.testing.assert_frame_equal(out, expected)

    for t in ("A", "B"):
        assert out[(t, "Close")].iloc[-1] == pytest.approx(bars[(t, "Close")].iloc[-1])
        o, h, lo, c = (out[(t, f)] for f in ("Open", "High", "Low", "Close"))
        assert (h >= np.maximum(o, c) - 1e-12).all()
        assert (lo <= np.minimum(o, c) + 1e-12).all()


def test_bar_permute_mismatched_tickers_raise():
    order = [("A", "Open"), ("B", "Open"), ("A", "High"), ("B", "High"),
             ("A", "Low"), ("B", "Low"), ("A", "Close"), ("B", "Close")]
    bars = _two_ticker_bars(order).drop(columns=[("B", "Close")])
    with pytest.raises(ValueError, match="'Close' columns"):
        bar_permute(bars, random_state=0)


def test_session_permute_n_below_one_raises():
    days = pd.date_range("2024-01-02", periods=3, freq="B")
    index = pd.DatetimeIndex([d + pd.Timedelta(minutes=5 * k) for d in days for k in range(4)])
    log_price = pd.Series(np.zeros(len(index)), index=index)
    with pytest.raises(ValueError, match="n must be >= 1"):
        session_permute(log_price, n=0)


def test_mcpt_nan_positions_raise():
    # NaN never equals NaN, so duplicate orderings holding NaN went undetected.
    rets = pd.Series([0.01, -0.02, 0.03, 0.01])
    positions = pd.Series([1.0, 1.0, np.nan, np.nan])
    with pytest.raises(ValueError, match="must not contain NaN"):
        mcpt(rets, positions, n=6, random_state=0, progress_bar=False)
