from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from qkit.utils.progress import tqdm


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation ignoring NaN pairs; NaN if constant or < 2 pairs."""
    keep = ~(np.isnan(x) | np.isnan(y))
    xv = x[keep]
    yv = y[keep]
    if len(xv) < 2:
        return np.nan

    rx = rankdata(xv)
    ry = rankdata(yv)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom == 0.0:
        return np.nan
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def _opt_threshold(
    signals: np.ndarray, rets: np.ndarray, min_trades: int = 30
) -> dict[str, float]:
    """
    Timothy Masters' fast threshold optimiser (OPT_THRESH.CPP).

    Private core used in hot permutation loops. Assumes `signals` is positively
    correlated with `rets`; callers must negate before passing if rho < 0.
    Use the public opt_threshold() for the correlation-aware API.

    Sweeps every distinct signal value as a candidate threshold using vectorized
    prefix and suffix win/loss sums.

    Rows where either input is NaN are dropped first.

    Returns dict with keys: pf_all, n_above, above_thresh, pf_above,
    n_below, below_thresh, pf_below.
    """
    min_trades = max(int(min_trades), 1)

    rets = np.asarray(rets, dtype=float)
    signals = np.asarray(signals, dtype=float)
    keep = ~(np.isnan(signals) | np.isnan(rets))
    rets, signals = rets[keep], signals[keep]
    n = len(signals)
    if n < 2:
        raise ValueError("need at least 2 observations where signal and return are both non-NaN")

    order = np.argsort(signals, kind="mergesort")
    s_sorted = signals[order]
    r_sorted = rets[order]

    pos = np.where(r_sorted > 0.0, r_sorted, 0.0)
    neg = np.where(r_sorted <= 0.0, -r_sorted, 0.0)
    cum_pos = np.cumsum(pos)
    cum_neg = np.cumsum(neg)
    rev_pos = np.cumsum(pos[:0:-1])[::-1]
    rev_neg = np.cumsum(neg[:0:-1])[::-1]

    pf_all = float(cum_pos[-1] / (cum_neg[-1] + 1e-30))
    is_boundary = s_sorted[1:] != s_sorted[:-1]
    below_counts = np.arange(1, n)
    above_counts = n - below_counts

    best_high_pf = pf_all
    best_high_index = 0
    valid_above = is_boundary & (above_counts >= min_trades)
    if np.any(valid_above):
        pf_above = np.where(valid_above, rev_pos / (rev_neg + 1e-30), -np.inf)
        best_split = int(np.argmax(pf_above))
        if pf_above[best_split] > best_high_pf:
            best_high_pf = float(pf_above[best_split])
            best_high_index = best_split + 1

    best_low_pf = -1.0
    best_low_index = n - 1
    valid_below = is_boundary & (below_counts >= min_trades)
    if np.any(valid_below):
        pf_below = np.where(valid_below, cum_neg[:-1] / (cum_pos[:-1] + 1e-30), -np.inf)
        best_split = int(np.argmax(pf_below))
        if pf_below[best_split] > best_low_pf:
            best_low_pf = float(pf_below[best_split])
            best_low_index = best_split + 1

    high_thresh = float(s_sorted[best_high_index])
    low_thresh = float(s_sorted[best_low_index])
    n_above = int(n - np.searchsorted(s_sorted, high_thresh, side="left"))
    n_below = int(np.searchsorted(s_sorted, low_thresh, side="left"))

    return {
        "pf_all": pf_all,
        "n_above": n_above,
        "above_thresh": high_thresh,
        "pf_above": best_high_pf,
        "n_below": n_below,
        "below_thresh": low_thresh,
        "pf_below": best_low_pf,
    }


def opt_threshold(
    signals: pd.Series, rets: pd.Series, min_trades: int = 30
) -> dict[str, float]:
    """
    Finds optimal long and short thresholds for a signal of any correlation direction.

    Auto-detects the Spearman correlation, flips the signal internally if negative,
    optimises, and returns thresholds in the original signal domain with
    direction-neutral names (OPT_THRESH.CPP).

    Args:
        signals: Indicator values (any correlation direction with returns).
        rets: Next-bar log returns aligned with `signals`.
        min_trades: Minimum number of trades to consider a threshold. Default 30.

    Returns:
        dict with keys:
            pf_all       – profit factor trading every bar (no threshold)
            rho          – Spearman correlation between signals and returns
            long_thresh  – optimal long-side threshold in original signal domain;
                           go long when signal >= long_thresh (rho >= 0 or NaN) or
                           signal <= long_thresh (rho < 0)
            pf_long      – profit factor of the long side at long_thresh
            n_long       – number of long trades at long_thresh
            short_thresh – optimal short-side threshold in original signal domain;
                           go short when signal < short_thresh (rho >= 0 or NaN) or
                           signal > short_thresh (rho < 0)
            pf_short     – profit factor of the short side at short_thresh
            n_short      – number of short trades at short_thresh
    """
    rets_arr = np.asarray(rets, dtype=float)
    signals_arr = np.asarray(signals, dtype=float)
    rho = _spearman_rho(signals_arr, rets_arr)

    flipped = bool(rho < 0)
    signals_opt = -signals_arr if flipped else signals_arr
    res = _opt_threshold(signals_opt, rets_arr, min_trades=min_trades)

    sign = -1 if flipped else 1
    return {
        "pf_all": res["pf_all"],
        "rho": rho,
        "long_thresh": sign * res["above_thresh"],
        "pf_long": res["pf_above"],
        "n_long": res["n_above"],
        "short_thresh": sign * res["below_thresh"],
        "pf_short": res["pf_below"],
        "n_short": res["n_below"],
    }


def _resolve_min_trades(
    n_obs: int,
    n_reps: int,
    floor_frac: float | None,
    min_trades: int | None,
) -> int:
    if n_reps < 1:
        raise ValueError(f"n_reps must be >= 1, got {n_reps}")
    if (floor_frac is None) == (min_trades is None):
        raise ValueError("Exactly one of 'floor_frac' or 'min_trades' must be specified")
    if floor_frac is not None:
        if not (0.0 < floor_frac <= 1.0):
            raise ValueError("'floor_frac' must be in the interval (0, 1].")
        return max(int(round(floor_frac * n_obs)), 1)
    if min_trades < 1:
        raise ValueError("'min_trades' must be an integer >= 1.")
    return int(min_trades)


def _original_indicator_stats(
    ind_mat: np.ndarray,
    target: np.ndarray,
    floor_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute observed correlation, thresholds, and profit factors for each indicator."""
    m = ind_mat.shape[1]
    rho0 = np.empty(m)
    long_pf0 = np.empty(m)
    short_pf0 = np.empty(m)
    best_pf0 = np.empty(m)
    long_thresh = np.empty(m)
    short_thresh = np.empty(m)

    for j in range(m):
        x = ind_mat[:, j]
        rho = _spearman_rho(x, target)
        flipped = bool(rho < 0)
        x_opt = -x if flipped else x
        rho0[j] = rho

        res = _opt_threshold(x_opt, target, min_trades=floor_n)
        long_pf0[j] = res["pf_above"]
        short_pf0[j] = res["pf_below"]
        best_pf0[j] = max(res["pf_above"], res["pf_below"])
        long_thresh[j] = -res["above_thresh"] if flipped else res["above_thresh"]
        short_thresh[j] = -res["below_thresh"] if flipped else res["below_thresh"]

    return rho0, long_pf0, short_pf0, best_pf0, long_thresh, short_thresh


class _PanelSweepCache:
    """Precomputed sort orders, boundary masks, and unit-norm ranks for NaN-free screening."""

    def __init__(self, ind_mat: np.ndarray, target: np.ndarray, floor_n: int) -> None:
        n, m = ind_mat.shape
        self.n = n
        self.m = m

        self.pos_target = np.where(target > 0.0, target, 0.0)
        self.neg_target = np.where(target <= 0.0, -target, 0.0)
        self.pf_all = float(self.pos_target.sum() / (self.neg_target.sum() + 1e-30))

        r_target = rankdata(target)
        r_target = r_target - r_target.mean()
        t_norm = float(np.linalg.norm(r_target))
        self.rank_target = r_target / t_norm if t_norm > 0.0 else np.full(n, np.nan)

        below_ok = np.arange(1, n) >= floor_n
        above_ok = (n - np.arange(1, n)) >= floor_n

        self.rank_ind = np.empty((m, n), dtype=float)
        self.order_asc = np.empty((m, n), dtype=np.intp)
        self.order_desc = np.empty((m, n), dtype=np.intp)
        self.valid_above_asc = np.empty((m, n - 1), dtype=bool)
        self.valid_below_asc = np.empty((m, n - 1), dtype=bool)
        self.valid_above_desc = np.empty((m, n - 1), dtype=bool)
        self.valid_below_desc = np.empty((m, n - 1), dtype=bool)

        for j in range(m):
            x = ind_mat[:, j]
            rx = rankdata(x)
            rx = rx - rx.mean()
            x_norm = float(np.linalg.norm(rx))
            self.rank_ind[j] = rx / x_norm if x_norm > 0.0 else np.nan

            asc = np.argsort(x, kind="mergesort")
            sx_asc = x[asc]
            bnd_asc = sx_asc[1:] != sx_asc[:-1]
            self.order_asc[j] = asc
            self.valid_above_asc[j] = bnd_asc & above_ok
            self.valid_below_asc[j] = bnd_asc & below_ok

            desc = np.argsort(-x, kind="mergesort")
            sx_desc = -x[desc]
            bnd_desc = sx_desc[1:] != sx_desc[:-1]
            self.order_desc[j] = desc
            self.valid_above_desc[j] = bnd_desc & above_ok
            self.valid_below_desc[j] = bnd_desc & below_ok

    def score_permutation(self, perm_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(long_pf, short_pf, best_pf)` across all indicators for one permutation."""
        rhos = self.rank_ind @ self.rank_target[perm_idx]
        flipped = rhos < 0.0

        orders = np.where(flipped[:, None], self.order_desc, self.order_asc)
        valid_above = np.where(flipped[:, None], self.valid_above_desc, self.valid_above_asc)
        valid_below = np.where(flipped[:, None], self.valid_below_desc, self.valid_below_asc)

        pos_p = self.pos_target[perm_idx][orders]
        neg_p = self.neg_target[perm_idx][orders]

        cum_pos = np.cumsum(pos_p, axis=1)
        cum_neg = np.cumsum(neg_p, axis=1)
        rev_pos = np.cumsum(pos_p[:, :0:-1], axis=1)[:, ::-1]
        rev_neg = np.cumsum(neg_p[:, :0:-1], axis=1)[:, ::-1]

        pf_above = np.where(valid_above, rev_pos / (rev_neg + 1e-30), -np.inf)
        lpf = np.maximum(self.pf_all, pf_above.max(axis=1))

        pf_below = np.where(valid_below, cum_neg[:, :-1] / (cum_pos[:, :-1] + 1e-30), -1.0)
        spf = pf_below.max(axis=1)
        return lpf, spf, np.maximum(lpf, spf)


def _score_permutation_with_nans(
    ind_mat: np.ndarray,
    r_perm: np.ndarray,
    floor_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = ind_mat.shape[1]
    lpf = np.empty(m)
    spf = np.empty(m)
    for j in range(m):
        x = ind_mat[:, j]
        rho = _spearman_rho(x, r_perm)
        x_opt = -x if rho < 0 else x
        res = _opt_threshold(x_opt, r_perm, min_trades=floor_n)
        lpf[j] = res["pf_above"]
        spf[j] = res["pf_below"]
    return lpf, spf, np.maximum(lpf, spf)


def evaluate_indicators(
    df: pd.DataFrame,
    *,
    n_reps: int = 100,
    floor_frac: float | None = None,
    min_trades: int | None = None,
    random_state: int | None = None,
) -> pd.DataFrame:
    """
    Evaluate a set of candidate indicators against next-bar returns, with
    permutation-based "solo" and selection-bias-corrected "unbiased" p-values
    (IND.CPP).

    Parameters
    ----------
    df : DataFrame
        Column 0 = next-bar log-returns, columns 1...m = indicators.
    n_reps : int
        Total permutations (the first is the real data). Must be >= 1.
    floor_frac : float | None
        Minimum fraction of observations that must be traded >= or <= threshold.
        Cannot be used with `min_trades`.
    min_trades : int | None
        Absolute minimum number of trades per side. Cannot be used with `floor_frac`.
    random_state : int | None
        Reproducible RNG seed.

    Returns
    -------
    DataFrame with one row per indicator and these columns:
        rho, long_thresh, short_thresh,
        long_pf, short_pf, best_pf,
        p_solo_long, p_solo_short, p_solo_best,
        p_unbiased_long, p_unbiased_short, p_unbiased_best
    """
    floor_n = _resolve_min_trades(len(df), n_reps, floor_frac, min_trades)
    rng = np.random.default_rng(random_state)

    target = df.iloc[:, 0].to_numpy(float)
    ind_mat = df.iloc[:, 1:].to_numpy(float)
    ind_names = df.columns[1:]
    n, m = ind_mat.shape

    rho0, long_pf0, short_pf0, best_pf0, long_thresh, short_thresh = _original_indicator_stats(
        ind_mat, target, floor_n
    )

    solo_long = np.ones(m, dtype=np.int64)
    solo_short = np.ones(m, dtype=np.int64)
    solo_best = np.ones(m, dtype=np.int64)
    unb_long = np.ones(m, dtype=np.int64)
    unb_short = np.ones(m, dtype=np.int64)
    unb_best = np.ones(m, dtype=np.int64)

    has_nan = bool(np.isnan(target).any() or np.isnan(ind_mat).any())
    cache = None if (has_nan or m == 0 or n_reps <= 1) else _PanelSweepCache(ind_mat, target, floor_n)

    for _ in tqdm(range(n_reps - 1)):
        if cache is not None:
            perm_idx = rng.permutation(n)
            lpf, spf, bpf = cache.score_permutation(perm_idx)
        else:
            r_perm = rng.permutation(target)
            lpf, spf, bpf = _score_permutation_with_nans(ind_mat, r_perm, floor_n)

        solo_long += lpf >= long_pf0
        solo_short += spf >= short_pf0
        solo_best += bpf >= best_pf0

        if m > 0:
            unb_long += lpf.max() >= long_pf0
            unb_short += spf.max() >= short_pf0
            unb_best += bpf.max() >= best_pf0

    out = pd.DataFrame(
        {
            "rho": rho0,
            "long_thresh": long_thresh,
            "short_thresh": short_thresh,
            "long_pf": long_pf0,
            "short_pf": short_pf0,
            "best_pf": best_pf0,
            "p_solo_long": solo_long / n_reps,
            "p_solo_short": solo_short / n_reps,
            "p_solo_best": solo_best / n_reps,
            "p_unbiased_long": unb_long / n_reps,
            "p_unbiased_short": unb_short / n_reps,
            "p_unbiased_best": unb_best / n_reps,
        },
        index=ind_names,
    )

    return out.sort_values("best_pf", ascending=False)


def evaluate_indicators_fam(
    df: pd.DataFrame,
    *,
    alpha: float = 0.05,
    n_reps: int = 100,
    floor_frac: float | None = None,
    min_trades: int | None = None,
    random_state: int | None = None,
    round_decimals: bool = True,
) -> pd.DataFrame:
    """
    Fast stepwise algorithm for familywise error control across a set of
    candidate indicators (IND_FAM.CPP).

    Parameters
    ----------
    df : DataFrame
        Column 0 = next-bar log-returns, columns 1...m = indicators.
    alpha : float
        Maximum familywise error rate (typically 0.05 or 0.01).
    n_reps : int
        Total permutations for computing null distributions. Must be >= 1.
    floor_frac : float | None
        Minimum fraction of observations that must be traded >= or <= threshold.
        Cannot be used with `min_trades`.
    min_trades : int | None
        Absolute minimum number of trades per side. Cannot be used with `floor_frac`.
    random_state : int | None
        Reproducible RNG seed.
    round_decimals : bool
        Whether to round decimal values in the output DataFrame to 4 places.

    Returns
    -------
    DataFrame with one row per indicator and these columns:
        rho, long_thresh, short_thresh,
        long_pf, short_pf, best_pf,
        right_tail_prob, rejected (whether the null hypothesis can be rejected)
    """
    floor_n = _resolve_min_trades(len(df), n_reps, floor_frac, min_trades)
    rng = np.random.default_rng(random_state)

    target = df.iloc[:, 0].to_numpy(float)
    ind_mat = df.iloc[:, 1:].to_numpy(float)
    ind_names = df.columns[1:]
    n, m = ind_mat.shape

    rho0, long_pf0, short_pf0, best_pf0, long_thresh, short_thresh = _original_indicator_stats(
        ind_mat, target, floor_n
    )
    sort_indices = np.argsort(best_pf0)
    sorted_crits = best_pf0[sort_indices]
    right_tail_counts = np.zeros(m, dtype=int)

    has_nan = bool(np.isnan(target).any() or np.isnan(ind_mat).any())
    cache = None if (has_nan or m == 0) else _PanelSweepCache(ind_mat, target, floor_n)

    for _ in tqdm(range(n_reps)):
        if cache is not None:
            perm_idx = rng.permutation(n)
            _, _, bpf = cache.score_permutation(perm_idx)
        else:
            r_perm = rng.permutation(target)
            _, _, bpf = _score_permutation_with_nans(ind_mat, r_perm, floor_n)

        if m > 0:
            running_max = np.maximum.accumulate(bpf[sort_indices])
            right_tail_counts[sort_indices] += running_max >= sorted_crits

    right_tail_probs = (right_tail_counts + 1) / (n_reps + 1)

    rejected = np.zeros(m, dtype=bool)
    for rank in reversed(range(m)):
        j = sort_indices[rank]
        if right_tail_probs[j] <= alpha:
            rejected[j] = True
        else:
            break

    out = pd.DataFrame(
        {
            "rho": rho0,
            "long_thresh": long_thresh,
            "short_thresh": short_thresh,
            "long_pf": long_pf0,
            "short_pf": short_pf0,
            "best_pf": best_pf0,
            "right_tail_prob": right_tail_probs,
            "rejected": rejected,
        },
        index=ind_names,
    )

    out = out.sort_values("best_pf", ascending=False)

    if round_decimals:
        decimal_places = {
            "rho": 3,
            "long_thresh": 2,
            "short_thresh": 2,
            "long_pf": 3,
            "short_pf": 3,
            "best_pf": 3,
            "right_tail_prob": 4,
        }
        out = out.round(decimal_places)

    return out


def _competitor_columns(df: pd.DataFrame, comp) -> tuple[pd.Series, pd.Series]:
    """(returns, signals) columns of one competitor, for any `competitors` format."""
    if isinstance(comp, str) and isinstance(df.columns, pd.MultiIndex):  # Markets
        return df[comp].iloc[:, 0], df[comp].iloc[:, 1]
    return df[comp[0]], df[comp[1]]  # (returns column, signals column)


def _trade_pf(trade_rets: np.ndarray) -> float:
    """Profit factor of the trades taken; NaN when there are no wins and no losses."""
    trade_rets = trade_rets[~np.isnan(trade_rets)]
    wins = trade_rets[trade_rets > 0].sum()
    losses = -trade_rets[trade_rets < 0].sum()
    if losses > 0:
        return wins / losses
    return np.inf if wins > 0 else np.nan


def optimal_params(
    df: pd.DataFrame,
    competitors: list,
    tuple_idx: int | None,
    *,
    min_trades_frac: float = 0.1,
    side: Literal[1, -1] = 1,
) -> pd.DataFrame:
    """
    A wrapper around `opt_threshold` used by the `superiority` family of tests.
    Handles various formats of `competitors`, separate trading sides, and
    clearly indicates when and in which direction trades are made.

    Args:
        df (pd.DataFrame): Data in various formats, depending on `competitors`:
            1) for competing indicators: first column is log returns, all the rest are indicators.
            2) for competing markets, same indicator for all: multi-index table with columns as tuples
            (A, r_log), (A, indicator), (B, r_log), (B, indicator), etc.
            3) for competing holding periods: first column is indicator, all the rest are log returns
            for each holding period, e.g. (r1, r2, ...).
        competitors (list): List of tuples to be picked out from `df` columns, depending on type of test:
            1) for competing indicators: list of tuples where first value is log returns
            [(`r_log`, `indicator1`), (`r_log`, `indicator2`)], etc.
            2) for competing markets: list of strings with market tickers, e.g. ['A', 'B'].
            3) for competing holding periods: list of tuples where first value is holding period log return (detrended),
            and second value is the indicator (same for all tuples), e.g. [(r1, indicator), (r2, indicator)].
        tuple_idx (int | None): Which position in the tuple represents the competitor name.
            If None, the whole tuple is used as the name. Ignored for competing markets.
        min_trades_frac (float, optional): Minimum fraction of observations in data which would be trades.
            Defaults to 0.1 (10%).
        side (Literal[-1, 1], optional): Trade long (1) or short (-1). Defaults to 1.

    Returns:
        pd.DataFrame: One row per competitor, sorted by ascending `pf`, with a
        RangeIndex and columns:
            - `competitor`: Competitor name
            - `idx`: Position of the competitor in `competitors`
            - `rho`: Spearman correlation
            - `trade`: Trade direction and threshold type (e.g. "long above", "short below")
            - `thresh`: Optimal threshold for the trade
            - `pf`: Optimized profit factor

    Raises:
        ValueError: If `competitors` is empty or `side` is not 1 or -1.
    """
    if not competitors:
        raise ValueError("competitors must not be empty")
    if side not in (1, -1):
        raise ValueError(f"side must be 1 or -1, got {side}")
    min_trades = int(len(df) * min_trades_frac)
    output = []
    for idx, comp in enumerate(competitors):
        rets, signals = _competitor_columns(df, comp)
        if isinstance(comp, str) or tuple_idx is None:
            comp_name = comp
        else:
            comp_name = comp[tuple_idx]

        opt_result = opt_threshold(signals, rets, min_trades=min_trades)
        rho = opt_result["rho"]
        flipped = bool(rho < 0)

        if side == 1:
            thresh = opt_result["long_thresh"]
            trade = "long below" if flipped else "long above"
            pf = opt_result["pf_long"]
        else:
            thresh = opt_result["short_thresh"]
            trade = "short above" if flipped else "short below"
            pf = opt_result["pf_short"]

        output.append(
            {
                "competitor": comp_name,
                "idx": idx,
                "rho": rho,
                "trade": trade,
                "thresh": thresh,
                "pf": pf,
            }
        )

    output = pd.DataFrame(output)
    return output.sort_values("pf", ascending=True).reset_index(drop=True)


def superiority(
    df: pd.DataFrame,
    competitors: list,
    tuple_idx: int | None = None,
    reps: int = 100,
    side: Literal[1, -1] = 1,
    min_trades_frac: float = 0.1,
    random_state: int = 0,
) -> np.ndarray:
    """
    Train/test superiority test for a set of competing indicators, markets,
    or holding periods (SUP1.CPP / SUP2.CPP / SUP3.CPP).

    The test rates each competitor relative to the competition, not its
    individual quality, by checking whether good training-set performance
    carries over to the test set. For validity, there shouldn't be excessive
    homogeneity nor a large quantity of worthless competitors.

    Args:
       df (pd.DataFrame): Data in various formats, depending on `competitors`:
            1) for competing indicators: first column is log returns, all the rest are indicators.
            2) for competing markets, same indicator for all: multi-index table with columns as tuples
            (A, r_log), (A, indicator), (B, r_log), (B, indicator), etc.
            3) for competing holding periods: first column is indicator, all the rest are log returns
            for each holding period, e.g. (r1, r2, ...).
        competitors (list): List of tuples to be picked out from `df` columns, depending on type of test
            (see `optimal_params`).
        tuple_idx (int | None): Which position in the tuple represents the competitor name
            (see `optimal_params`). Names are only labels and do not affect the result.
        reps (int, optional): Number of random train/test splits to run. Defaults to 100.
        side (Literal[-1, 1], optional): Trade long (1) or short (-1). Defaults to 1.
        min_trades_frac (float, optional): Minimum fraction of observations in data which would be trades.
            Defaults to 0.1 (10%).
        random_state (int, optional): RNG seed for reproducibility. Defaults to 0.

    Returns:
        np.ndarray: Failure rate of each rank - the fraction of train/test
        splits in which that rank's competitor failed to beat the median
        test-set performance. Ranks are by training-set profit factor,
        worst first.

    On the test split each competitor trades its training threshold on the
    chosen side: long at or beyond the long threshold, short strictly beyond
    the short threshold (as in `opt_threshold`). Its test performance is the
    profit factor of those trades. A competitor with no winning or losing
    test trades counts as a failure, and the median is taken over the others.

    Raises:
        ValueError: If `competitors` is empty, `side` is not 1 or -1, or
            `reps < 1`.
    """
    if not competitors:
        raise ValueError("competitors must not be empty")
    if side not in (1, -1):
        raise ValueError(f"side must be 1 or -1, got {side}")
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")

    rng = np.random.default_rng(random_state)
    n_obs = len(df)
    n_comp = len(competitors)
    half = n_obs // 2
    min_trades = int(half * min_trades_frac)
    failure_counts = np.zeros(n_comp)

    # Pre-extract arrays once instead of slicing DataFrames on every split.
    comp_arrays = []
    for comp in competitors:
        rets_s, sig_s = _competitor_columns(df, comp)
        comp_arrays.append((rets_s.to_numpy(dtype=float), sig_s.to_numpy(dtype=float)))

    train_pfs = np.empty(n_comp)
    test_pfs = np.empty(n_comp)

    for _ in tqdm(range(reps)):
        idx = rng.permutation(n_obs)
        train_idx = idx[:half]
        test_idx = idx[half:]

        for c_idx, (rets_arr, sig_arr) in enumerate(comp_arrays):
            r_tr = rets_arr[train_idx]
            s_tr = sig_arr[train_idx]
            rho = _spearman_rho(s_tr, r_tr)
            flipped = bool(rho < 0)
            res = _opt_threshold(-s_tr if flipped else s_tr, r_tr, min_trades=min_trades)

            if side == 1:
                thresh = -res["above_thresh"] if flipped else res["above_thresh"]
                train_pfs[c_idx] = res["pf_above"]
            else:
                thresh = -res["below_thresh"] if flipped else res["below_thresh"]
                train_pfs[c_idx] = res["pf_below"]

            r_te = rets_arr[test_idx]
            s_te = sig_arr[test_idx]
            if side == 1:
                trades = s_te <= thresh if flipped else s_te >= thresh
            else:
                trades = s_te > thresh if flipped else s_te < thresh
            test_pfs[c_idx] = _trade_pf(side * r_te[trades])

        sort_key = np.argsort(train_pfs, kind="mergesort")
        traded = ~np.isnan(test_pfs)
        median_test_pf = float(np.median(test_pfs[traded])) if traded.any() else np.nan
        # NaN (no test trades) compares False, so it counts as a failure
        failure_counts += ~(test_pfs[sort_key] > median_test_pf)

    return failure_counts / reps
