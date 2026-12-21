import numpy as np
import pandas as pd
import pytest

from qkit.algos.bootstrap import boot_conf_BCa, bootstrap_drawdowns


@pytest.fixture
def returns():
    return np.random.default_rng(0).normal(loc=0.0005, scale=0.01, size=300)


def test_bounds_are_ordered(returns):
    lo, hi = boot_conf_BCa(returns, n_boot=300, random_state=1)
    assert lo < hi


def test_bounds_bracket_mean_for_symmetric_data(returns):
    lo, hi = boot_conf_BCa(returns, n_boot=300, random_state=1)
    assert lo < returns.mean() < hi


@pytest.mark.parametrize("random_state", [0, 42])
def test_deterministic_with_random_state(returns, random_state):
    a = boot_conf_BCa(returns, n_boot=200, random_state=random_state)
    b = boot_conf_BCa(returns, n_boot=200, random_state=random_state)
    assert a == b


def test_works_with_alternative_stat_func(returns):
    lo, hi = boot_conf_BCa(returns, stat_func=np.median, n_boot=300, random_state=1)
    assert lo < hi


# ---------------------------------------------------------------------------
# bootstrap_drawdowns
# ---------------------------------------------------------------------------

def test_bca_too_few_observations_raises():
    with pytest.raises(ValueError, match="at least 2"):
        boot_conf_BCa(np.array([0.01]))


def test_bca_series_matches_ndarray(returns):
    kw = dict(n_boot=200, random_state=0)
    assert boot_conf_BCa(pd.Series(returns), **kw) == boot_conf_BCa(returns, **kw)


def test_bca_extreme_level_stays_in_bounds_and_ordered():
    # One large outlier gives near-maximal |acceleration|; with an extreme
    # confidence level the BCa mapping passes its singularity. This used to
    # index past the end of the bootstrap sample.
    x = np.r_[np.random.default_rng(0).normal(0, 0.01, 40), -1.0]
    lo, hi = boot_conf_BCa(x, low_conf=1e-12, high_conf=0.9, random_state=0)
    assert lo <= hi


def test_bootstrap_drawdowns_shape_and_sign(returns):
    dd = bootstrap_drawdowns(returns, n_draws=50, n_reps=200, random_state=0)
    assert dd.shape == (200,)
    assert dd.dtype == float
    assert np.all(dd >= 0.0)  # positive magnitudes, matching max_log_drawdown


@pytest.mark.parametrize("random_state", [0, 42])
def test_bootstrap_drawdowns_deterministic_with_random_state(returns, random_state):
    a = bootstrap_drawdowns(returns, n_draws=50, n_reps=100, random_state=random_state)
    b = bootstrap_drawdowns(returns, n_draws=50, n_reps=100, random_state=random_state)
    np.testing.assert_array_equal(a, b)


def test_bootstrap_drawdowns_constant_losses_is_exact():
    # Every draw is -1, so a window of 12 must give exactly 12.
    dd = bootstrap_drawdowns(np.full(6, -1.0), n_draws=12, n_reps=20, random_state=0)
    assert np.all(dd == 12.0)


def test_bootstrap_drawdowns_peak_starts_at_zero():
    # A path that never makes a new high is measured from bar one: 15 losses of
    # 1R is a 15R drawdown, not 14R.
    dd = bootstrap_drawdowns(np.full(3, -1.0), n_draws=15, n_reps=5, random_state=0)
    assert dd[0] == pytest.approx(15.0)


def test_bootstrap_drawdowns_matches_replaced_per_rep_loop(returns):
    """The vectorized draw must be bit-identical to the loop it replaced."""
    from qkit.algos.permutation import max_log_drawdown

    n_reps, n_draws, random_state = 300, 25, 42
    rng = np.random.default_rng(random_state)
    expected = np.empty(n_reps)
    for i in range(n_reps):
        idx = rng.integers(returns.size, size=n_draws, endpoint=False)
        expected[i] = max_log_drawdown(returns[idx])

    actual = bootstrap_drawdowns(returns, n_draws=n_draws, n_reps=n_reps, random_state=random_state)
    np.testing.assert_array_equal(actual, expected)


def test_bootstrap_drawdowns_large_window_stays_finite(returns):
    """n_draws far above the internal chunking threshold still works."""
    dd = bootstrap_drawdowns(returns, n_draws=3_000, n_reps=50, random_state=5)
    assert dd.shape == (50,)
    assert np.all(np.isfinite(dd)) and np.all(dd >= 0.0)


def test_bootstrap_drawdowns_blocks_deepen_clustered_losses():
    """
    IID resampling scatters clustered losses and understates drawdown; block
    resampling preserves the runs, so drawdowns get monotonically deeper.
    """
    clustered = np.array([-1.0] * 10 + [1.0] * 10)
    means = [
        bootstrap_drawdowns(clustered, 40, 4_000, block=b, random_state=1).mean()
        for b in (1, 2, 5, 10)
    ]
    assert means == sorted(means)
    assert means[-1] > means[0] * 1.5


def test_bootstrap_drawdowns_block_one_is_iid_default(returns):
    a = bootstrap_drawdowns(returns, n_draws=30, n_reps=100, random_state=3)
    b = bootstrap_drawdowns(returns, n_draws=30, n_reps=100, block=1, random_state=3)
    np.testing.assert_array_equal(a, b)


def test_bootstrap_drawdowns_block_longer_than_input_wraps():
    dd = bootstrap_drawdowns(np.full(3, -1.0), n_draws=10, n_reps=5, block=7, random_state=0)
    assert np.all(dd == 10.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_draws": 0},
        {"n_draws": -1},
        {"n_draws": 5, "n_reps": 0},
        {"n_draws": 5, "block": 0},
    ],
)
def test_bootstrap_drawdowns_invalid_args_raise(kwargs):
    with pytest.raises(ValueError):
        bootstrap_drawdowns(np.full(10, -0.01), **kwargs)


def test_bootstrap_drawdowns_empty_input_raises():
    with pytest.raises(ValueError):
        bootstrap_drawdowns(np.array([]), n_draws=5)


def test_boot_conf_bca_n_boot_below_two_raises(returns):
    for n_boot in (0, 1):
        with pytest.raises(ValueError, match="n_boot must be >= 2"):
            boot_conf_BCa(returns, n_boot=n_boot, random_state=0)


@pytest.mark.parametrize(
    "low_conf, high_conf",
    [(0.0, 0.9), (0.1, 1.0), (0.9, 0.1), (0.5, 0.5), (-0.1, 0.9)],
)
def test_boot_conf_bca_invalid_levels_raise(returns, low_conf, high_conf):
    # Swapped levels used to return a lower bound above the upper bound.
    with pytest.raises(ValueError, match="0 < low_conf < high_conf < 1"):
        boot_conf_BCa(returns, low_conf=low_conf, high_conf=high_conf, random_state=0)
