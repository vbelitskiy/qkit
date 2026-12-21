import numpy as np
import pandas as pd
import pytest

from qkit.algos.selection import (
    _trade_pf,
    evaluate_indicators,
    evaluate_indicators_fam,
    optimal_params,
    superiority,
    opt_threshold,
)


def test_opt_threshold_positive_correlation():
    rng = np.random.default_rng(0)
    signals = np.arange(100, dtype=float)
    rets = np.where(signals >= 50, 0.01, -0.01) + rng.normal(0, 0.001, size=100)

    res = opt_threshold(pd.Series(signals), pd.Series(rets), min_trades=10)

    expected_keys = {"pf_all", "rho", "long_thresh", "pf_long", "n_long", "short_thresh", "pf_short", "n_short"}
    assert set(res) == expected_keys

    assert res["rho"] > 0
    assert res["pf_long"] >= res["pf_all"]
    assert res["n_long"] > 0
    assert res["n_short"] > 0
    assert res["long_thresh"] >= 50.0  # optimal long threshold in the high-signal region


def test_opt_threshold_negative_correlation():
    rng = np.random.default_rng(0)
    signals = np.arange(100, dtype=float)
    # negatively correlated: low signal → positive return
    rets = np.where(signals < 50, 0.01, -0.01) + rng.normal(0, 0.001, size=100)

    res = opt_threshold(pd.Series(signals), pd.Series(rets), min_trades=10)

    assert res["rho"] < 0
    assert res["pf_long"] >= res["pf_all"]
    assert res["n_long"] > 0
    assert res["n_short"] > 0
    # long_thresh is in original signal space; go long when signal <= long_thresh
    assert res["long_thresh"] <= 50.0  # optimal long threshold in the low-signal region


@pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")
def test_opt_threshold_constant_signal_keeps_threshold_sign():
    # rho is NaN: the signal is not flipped, so the thresholds must not be negated
    rng = np.random.default_rng(0)
    res = opt_threshold(pd.Series(np.full(100, 5.0)), pd.Series(rng.normal(0, 0.01, 100)),
                        min_trades=10)
    assert np.isnan(res["rho"])
    assert res["long_thresh"] == 5.0
    assert res["short_thresh"] == 5.0


def test_opt_threshold_drops_nan_rows():
    rng = np.random.default_rng(1)
    signals = pd.Series(rng.normal(0, 1, 200))
    rets = pd.Series(0.01 * signals + rng.normal(0, 0.01, 200))
    s_nan, r_nan = signals.copy(), rets.copy()
    s_nan.iloc[[0, 10]] = np.nan
    r_nan.iloc[[20]] = np.nan
    keep = s_nan.notna() & r_nan.notna()

    res = opt_threshold(s_nan, r_nan, min_trades=20)
    ref = opt_threshold(signals[keep], rets[keep], min_trades=20)
    assert all(np.isfinite(res[k]) for k in ("pf_all", "pf_long", "pf_short"))
    for key in ref:
        assert res[key] == pytest.approx(ref[key])


@pytest.fixture
def indicator_df():
    rng = np.random.default_rng(0)
    n = 200
    target = rng.normal(0, 0.01, size=n)
    informative = target * 5 + rng.normal(0, 0.01, size=n)
    noise = rng.normal(0, 1, size=n)

    return pd.DataFrame(
        {
            "r_log": target,
            "informative": informative,
            "noise": noise,
        }
    )


def test_evaluate_indicators_structure(indicator_df):
    out = evaluate_indicators(indicator_df, n_reps=5, min_trades=10, random_state=0)

    assert set(out.index) == {"informative", "noise"}
    expected_cols = {
        "rho",
        "long_thresh",
        "short_thresh",
        "long_pf",
        "short_pf",
        "best_pf",
        "p_solo_long",
        "p_solo_short",
        "p_solo_best",
        "p_unbiased_long",
        "p_unbiased_short",
        "p_unbiased_best",
    }
    assert expected_cols.issubset(out.columns)

    p_cols = [c for c in out.columns if c.startswith("p_")]
    assert ((out[p_cols] >= 0) & (out[p_cols] <= 1)).all().all()


@pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")
def test_evaluate_indicators_constant_indicator_keeps_threshold_sign(indicator_df):
    df = indicator_df.assign(const=5.0)
    out = evaluate_indicators(df, n_reps=3, min_trades=10, random_state=0)
    assert out.loc["const", "long_thresh"] == 5.0
    assert out.loc["const", "short_thresh"] == 5.0

    fam = evaluate_indicators_fam(df, n_reps=3, min_trades=10, random_state=0)
    assert fam.loc["const", "long_thresh"] == 5.0


def test_evaluate_indicators_requires_one_of_floor_frac_or_min_trades(indicator_df):
    with pytest.raises(ValueError):
        evaluate_indicators(indicator_df, n_reps=5)
    with pytest.raises(ValueError):
        evaluate_indicators(indicator_df, n_reps=5, floor_frac=0.1, min_trades=10)


def test_evaluate_indicators_fam_structure(indicator_df):
    out = evaluate_indicators_fam(
        indicator_df, n_reps=5, min_trades=10, random_state=0
    )

    assert set(out.index) == {"informative", "noise"}
    assert {"right_tail_prob", "rejected"}.issubset(out.columns)
    assert ((out["right_tail_prob"] >= 0) & (out["right_tail_prob"] <= 1)).all()
    assert out["rejected"].dtype == bool


@pytest.fixture
def competing_indicators_df():
    rng = np.random.default_rng(1)
    n = 240
    r_log = rng.normal(0, 0.01, size=n)
    ind1 = r_log * 5 + rng.normal(0, 0.01, size=n)
    ind2 = rng.normal(0, 1, size=n)
    return pd.DataFrame({"r_log": r_log, "ind1": ind1, "ind2": ind2})


def test_optimal_params_structure(competing_indicators_df):
    competitors = [("r_log", "ind1"), ("r_log", "ind2")]
    out = optimal_params(competing_indicators_df, competitors, tuple_idx=1)

    assert set(out.columns) == {"competitor", "idx", "rho", "trade", "thresh", "pf"}
    assert set(out["competitor"]) == {"ind1", "ind2"}
    # sorted ascending by pf
    assert list(out["pf"]) == sorted(out["pf"])


def test_superiority_returns_failure_rates_in_unit_interval(competing_indicators_df):
    competitors = [("r_log", "ind1"), ("r_log", "ind2")]
    failure_rates = superiority(
        competing_indicators_df, competitors, tuple_idx=1, reps=3, random_state=0
    )

    assert failure_rates.shape == (2,)
    assert ((failure_rates >= 0) & (failure_rates <= 1)).all()


@pytest.mark.parametrize("random_state", [0, 42])
def test_evaluate_indicators_deterministic_with_random_state(indicator_df, random_state):
    kw = dict(n_reps=5, min_trades=10, random_state=random_state)
    pd.testing.assert_frame_equal(
        evaluate_indicators(indicator_df, **kw), evaluate_indicators(indicator_df, **kw)
    )


@pytest.mark.parametrize("random_state", [0, 42])
def test_evaluate_indicators_fam_deterministic_with_random_state(indicator_df, random_state):
    kw = dict(n_reps=5, min_trades=10, random_state=random_state)
    pd.testing.assert_frame_equal(
        evaluate_indicators_fam(indicator_df, **kw), evaluate_indicators_fam(indicator_df, **kw)
    )


@pytest.mark.parametrize("random_state", [0, 42])
def test_superiority_deterministic_with_random_state(competing_indicators_df, random_state):
    competitors = [("r_log", "ind1"), ("r_log", "ind2")]
    kw = dict(tuple_idx=1, reps=3, random_state=random_state)
    np.testing.assert_array_equal(
        superiority(competing_indicators_df, competitors, **kw),
        superiority(competing_indicators_df, competitors, **kw),
    )


@pytest.fixture
def drift_competitors():
    """Competitor "a" has a strong negative drift, so its short trades win on
    any split; "b" and "c" are pure noise."""
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({
        "r_a": -0.003 + rng.normal(0, 0.01, n), "s_a": rng.normal(0, 1, n),
        "r_b": rng.normal(0, 0.01, n), "s_b": rng.normal(0, 1, n),
        "r_c": rng.normal(0, 0.01, n), "s_c": rng.normal(0, 1, n),
    })
    return df, [("r_a", "s_a"), ("r_b", "s_b"), ("r_c", "s_c")]


def test_superiority_short_side_scores_short_trades(drift_competitors):
    # The best training competitor (short side of the drifting market) must keep
    # beating the median on the test split. Scoring long trades there, as the
    # old code did, made it fail on every split.
    df, competitors = drift_competitors
    failure_rates = superiority(df, competitors, reps=30, side=-1, random_state=0)
    assert failure_rates[-1] <= 0.1


def test_superiority_does_not_touch_global_rng(competing_indicators_df):
    competitors = [("r_log", "ind1"), ("r_log", "ind2")]
    np.random.seed(123)
    expected = np.random.random()
    np.random.seed(123)
    superiority(competing_indicators_df, competitors, tuple_idx=1, reps=2, random_state=0)
    assert np.random.random() == expected


def test_superiority_default_tuple_idx_works_for_tuples(competing_indicators_df):
    competitors = [("r_log", "ind1"), ("r_log", "ind2")]
    np.testing.assert_array_equal(
        superiority(competing_indicators_df, competitors, reps=3, random_state=0),
        superiority(competing_indicators_df, competitors, tuple_idx=1, reps=3, random_state=0),
    )


def test_optimal_params_tuple_idx_none_uses_whole_tuple(competing_indicators_df):
    competitors = [("r_log", "ind1"), ("r_log", "ind2")]
    out = optimal_params(competing_indicators_df, competitors, tuple_idx=None)
    assert set(out["competitor"]) == set(competitors)


def test_trade_pf_edge_cases():
    assert _trade_pf(np.array([0.02, -0.01])) == pytest.approx(2.0)
    assert _trade_pf(np.array([0.01, 0.02])) == np.inf
    assert np.isnan(_trade_pf(np.array([])))
    assert np.isnan(_trade_pf(np.array([0.0, np.nan])))


def test_optimal_params_index_is_fresh_range(competing_indicators_df):
    competitors = [("r_log", "ind1"), ("r_log", "ind2")]
    out = optimal_params(competing_indicators_df, competitors, tuple_idx=1)
    pd.testing.assert_index_equal(out.index, pd.RangeIndex(len(competitors)))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"competitors": []}, "competitors must not be empty"),
        ({"side": 2}, "side must be 1 or -1"),
        ({"side": 0}, "side must be 1 or -1"),
    ],
)
def test_optimal_params_invalid_input_raises(competing_indicators_df, kwargs, match):
    args = {"competitors": [("r_log", "ind1")], "tuple_idx": 1, **kwargs}
    with pytest.raises(ValueError, match=match):
        optimal_params(competing_indicators_df, **args)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"competitors": []}, "competitors must not be empty"),
        ({"side": 2}, "side must be 1 or -1"),
        ({"reps": 0}, "reps must be >= 1"),
    ],
)
def test_superiority_invalid_input_raises(competing_indicators_df, kwargs, match):
    args = {"competitors": [("r_log", "ind1"), ("r_log", "ind2")], "tuple_idx": 1, **kwargs}
    with pytest.raises(ValueError, match=match):
        superiority(competing_indicators_df, **args)


@pytest.mark.parametrize("func", [evaluate_indicators, evaluate_indicators_fam])
def test_evaluate_indicators_n_reps_below_one_raises(indicator_df, func):
    with pytest.raises(ValueError, match="n_reps must be >= 1"):
        func(indicator_df, n_reps=0, min_trades=10)


def test_evaluate_indicators_single_rep_gives_unit_pvalues(indicator_df):
    # n_reps counts the real data, so 1 means no permutations: every p-value is 1.
    out = evaluate_indicators(indicator_df, n_reps=1, min_trades=10, random_state=0)
    p_cols = [c for c in out.columns if c.startswith("p_")]
    assert (out[p_cols] == 1.0).all().all()
