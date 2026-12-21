import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from qkit.algos.bootstrap import bootstrap_drawdowns
from qkit.algos.selection import _opt_threshold
from qkit.metrics.performance import profit_factor


def price_permute(
    data: pd.Series | pd.DataFrame, n: int = 1, random_state: int | None = None
) -> pd.DataFrame:
    """
    Permute log price while preserving trend and volatility from the first observation to the last.

    Permutes the changes (first differences) of the input, keeping the first
    value fixed and reconstructing via cumsum — so every permutation starts
    and ends at the same values as the original (PRICE_PERMUTE.CPP).

    For a single permutation, preserves column names in the result.
    For multiple permutations:
        - If input is a Series, column names are integers 0...n-1.
        - If input is a DataFrame, columns are a MultiIndex of (rep, ticker).
          The same permutation is applied across all columns/markets for a
          given replication, preserving intermarket correlation.

    Args:
        data (pd.Series | pd.DataFrame): Log prices for one or more markets.
        n (int, optional): Number of permutations to perform. Defaults to 1.
        random_state (int | None): Random seed for reproducibility. Defaults to None.

    Returns:
        pd.DataFrame: Table with permuted price series.
    """

    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if len(data) == 0:
        raise ValueError("data must not be empty")

    is_series = isinstance(data, pd.Series)
    df = data.to_frame(name=data.name) if is_series else data.copy()
    rng = np.random.default_rng(random_state)

    base = df.iloc[[0]]
    changes = df.diff()
    idx = np.arange(1, len(df))

    perm_idx = np.array([rng.permutation(idx) for _ in range(n)])
    arr_list = [
        np.concatenate((base.values, changes.iloc[p_i].values), axis=0)
        for p_i in perm_idx
    ]

    cols = None
    if n == 1:
        cols = df.columns
    elif n > 1 and is_series:
        cols = list(range(n))
    else:
        tuples = [(r, c) for r in list(range(n)) for c in data.columns.values]
        cols = pd.MultiIndex.from_tuples(tuples, names=["rep", "ticker"])

    result = pd.DataFrame(
        data=np.column_stack(arr_list), columns=cols, index=data.index
    ).cumsum()

    return result


def bar_permute(
    bars: pd.DataFrame,
    n: int = 1,
    random_state: int | None = None,
    basis_idx: int = 0,
) -> pd.DataFrame:
    """
    Permute OHLC bars while preserving intra- and inter-bar relationships (trend, volatility, and market correlations)
    from the first observation to the last.

    Splits each bar into an "intra-bar" triplet (High, Low, Close as
    differences from that bar's Open) and an "inter-bar" gap (the change
    from the prior bar's Close to this bar's Open), then shuffles each set
    independently (PRICE_PERMUTE.CPP BarPermute).

    Passed `bars` MUST have ['Open', 'High', 'Low', 'Close'] columns.

    Args:
        bars (pd.DataFrame): DataFrame with MultiIndex columns (ticker, field), where fields are 'Open', 'High', 'Low', 'Close'.
        n (int, optional): Number of independent permutations to perform. Defaults to 1.
        random_state (int, optional): Random seed for reproducibility. Defaults to None.
        basis_idx (int, optional): Row index that stays unchanged and anchors the permutation. Defaults to 0.

    Returns:
        pd.DataFrame: Permuted OHLC log bars with the same structure as the input.

    Raises:
        ValueError: If `n < 1`, `bars` has fewer than 2 rows, `basis_idx` is
            out of range, or the High, Low or Close tickers differ from the
            Open tickers. The tickers may be in any column order.
    """

    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if len(bars) < 2:
        raise ValueError(f"bars must have at least 2 rows, got {len(bars)}")
    if basis_idx < 0 or basis_idx >= len(bars) - 1:
        raise ValueError("basis_idx must be in [0, len(bars)-2]")

    rng = np.random.default_rng(random_state)

    # ---------- split fields ------------------------------------------------
    # Every field is aligned to the Open columns, so the arithmetic below
    # pairs each ticker with itself whatever the input column order.
    opens = bars.xs("Open", level=1, axis=1)
    tickers = opens.columns

    def _field(name: str) -> pd.DataFrame:
        frame = bars.xs(name, level=1, axis=1)
        if len(frame.columns) != len(tickers) or set(frame.columns) != set(tickers):
            raise ValueError(
                f"'{name}' columns {list(frame.columns)} do not match "
                f"'Open' columns {list(tickers)}"
            )
        return frame[tickers]

    highs = _field("High")
    lows = _field("Low")
    closes = _field("Close")

    # rows that WILL be permuted
    perm_rows = np.arange(basis_idx + 1, len(bars))
    n_perm = perm_rows.size

    # inter-bar gaps correspond to rows (basis+1 .. end)  ==> index = row-1
    gaps = opens.values[1:] - closes.values[:-1]
    gaps = gaps[perm_rows - 1]

    # intra-bar triples for the rows that will be permuted
    rel_high = (highs - opens).values[perm_rows]
    rel_low = (lows - opens).values[perm_rows]
    rel_close = (closes - opens).values[perm_rows]

    def _one_rep():
        idx_gap = rng.permutation(n_perm)
        idx_trio = rng.permutation(n_perm)

        new_o = opens.values.copy()
        new_h = highs.values.copy()
        new_l = lows.values.copy()
        new_c = closes.values.copy()

        prev_close = closes.values[basis_idx]

        for k, row in enumerate(perm_rows):
            # use each gap and triple exactly once
            open_vec = prev_close + gaps[idx_gap[k]]

            new_o[row] = open_vec
            trio_id = idx_trio[k]
            new_h[row] = open_vec + rel_high[trio_id]
            new_l[row] = open_vec + rel_low[trio_id]
            new_c[row] = open_vec + rel_close[trio_id]

            prev_close = new_c[row]

        df = (
            pd.concat(
                {
                    "Open": pd.DataFrame(
                        new_o, index=bars.index, columns=opens.columns
                    ),
                    "High": pd.DataFrame(
                        new_h, index=bars.index, columns=opens.columns
                    ),
                    "Low": pd.DataFrame(new_l, index=bars.index, columns=opens.columns),
                    "Close": pd.DataFrame(
                        new_c, index=bars.index, columns=opens.columns
                    ),
                },
                axis=1,
            )
            .swaplevel(0, 1, axis=1)
            .sort_index(axis=1)
        )

        return df

    reps = [_one_rep() for _ in range(n)]
    if n == 1:
        return reps[0]

    # add replication level
    out = pd.concat(
        {rep: df for rep, df in enumerate(reps)},
        axis=1,
        names=["rep", "ticker", "field"],
    )
    return out


def session_permute(
    log_price: pd.Series,
    n: int = 1,
    random_state: int | None = None,
) -> pd.DataFrame:
    """
    Permute intraday log price session-by-session, preserving each session's own
    shape and the overnight-gap distribution, but destroying cross-session
    predictability.

    Unlike `price_permute`/`bar_permute`, which pool the entire history into one
    shuffle (risking artifacts like an overnight-sized jump landing mid-session),
    this groups the index by calendar day first. The first session is the basis
    and is left unchanged. For every other session, each replication:

    1. Reshuffles that session's own bar-to-bar log changes (first value pinned
       at the session's own open, via cumsum of permuted diffs) — this preserves
       each session's own net intraday change and avoids homogenizing day ranges
       across the whole history.
    2. Independently permutes which (reshuffled) session lands in which
       chronological slot, restricted to slots of the same bar count — sessions
       are rarely all the same length (holidays, early closes, data gaps), and
       reassigning a shorter/longer session into a slot would misalign the index.
    3. Independently permutes the vector of overnight gaps (close of one session
       to open of the next) across all junctions — gaps are scalars, so no
       length constraint applies here.

    Reconstruction is additive from the unchanged basis session. Because steps 2
    and 3 only reorder the same multisets of session-net-changes and gaps, the
    overall start/end of the series (global trend) is preserved exactly, same as
    `price_permute`.

    Args:
        log_price (pd.Series): Log prices with a DatetimeIndex, one or more
            sessions (calendar days), no session spanning midnight.
        n (int, optional): Number of permutations to perform. Defaults to 1.
        random_state (int | None): Random seed for reproducibility. Defaults to None.

    Returns:
        pd.DataFrame: Permuted log-price columns (0...n-1, or the original name
        when n == 1), same index as the input.

    Raises:
        ValueError: If `n < 1` or there are fewer than 2 sessions.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    rng = np.random.default_rng(random_state)

    session_id = log_price.index.normalize()
    sessions = [grp.to_numpy() for _, grp in log_price.groupby(session_id)]
    n_sessions = len(sessions)
    if n_sessions < 2:
        raise ValueError("Need at least 2 sessions (1 basis + >=1 to permute).")

    basis = sessions[0]
    non_basis = sessions[1:]
    lens = np.array([len(s) for s in non_basis])
    gaps = np.array(
        [
            non_basis[i][0] - (basis[-1] if i == 0 else non_basis[i - 1][-1])
            for i in range(len(non_basis))
        ]
    )
    zeroed = [s - s[0] for s in non_basis]

    buckets: dict[int, list[int]] = {}
    for i, length in enumerate(lens):
        buckets.setdefault(length, []).append(i)

    reps = []
    for _ in range(n):
        shuffled_shapes = []
        for z in zeroed:
            if len(z) > 1:
                d = rng.permutation(np.diff(z))
                shuffled_shapes.append(np.concatenate(([0.0], np.cumsum(d))))
            else:
                shuffled_shapes.append(z.copy())

        slot_shape_idx = np.empty(len(lens), dtype=int)
        for length, idxs in buckets.items():
            idxs = np.array(idxs)
            slot_shape_idx[idxs] = rng.permutation(idxs)

        perm_gaps = rng.permutation(gaps)

        out_sessions = [basis]
        prev_close = basis[-1]
        for slot in range(len(lens)):
            shape = shuffled_shapes[slot_shape_idx[slot]]
            new_session = prev_close + perm_gaps[slot] + shape
            out_sessions.append(new_session)
            prev_close = new_session[-1]

        reps.append(np.concatenate(out_sessions))

    cols = list(range(n)) if n > 1 else [log_price.name]
    return pd.DataFrame(np.column_stack(reps), columns=cols, index=log_price.index)


def p_value(x: pd.Series, threshold: float) -> float:
    """
    Computes probability p = (k + 1) / (m + 1) where k is the number of times the criterion on a shuffled series
    equals or exceeds that of the original unshuffled data, and `m` is the number of shuffles (OVERFIT.CPP)

    Args:
        x (pd.Series): A series of criterion values from permuted/shuffled data.
        threshold (float): Value of original (unpermuted) criterion.

    Returns:
        float: Probability in decimal form (0.05 -> 5%).
    """
    return ((x >= threshold).sum() + 1) / (len(x) + 1)


def mcpt(
    rets: pd.Series,
    positions: pd.Series,
    n: int = 100,
    random_state: int | None = None,
    progress_bar: bool = True,
    force_uniqueness: bool = True,
) -> pd.Series:
    """
    Monte Carlo "Luck vs Skill" permutation test of profit factor.

    Permutes the position labels (preserving the original long/short/flat
    proportions) and recomputes the profit factor for each permutation
    (OVERFIT.CPP).

    Args:
        rets (pd.Series): Series of log returns.
        positions (pd.Series): Series of positions [-1, 0, 1], without NaN
            (use 0 for flat bars).
        n (int): Number of permutations.
        random_state (int): Seed for reproducibility.
        progress_bar (bool): Show tqdm progress bar.
        force_uniqueness (bool): Ensure each permutation is unique.

    Returns:
        pd.Series: Sorted profit factors for each permutation.

    Raises:
        ValueError: If `positions` contains NaN, or if `force_uniqueness` is
            set and `positions` has fewer than `n` distinct orderings (e.g.
            constant or very short).
    """
    from qkit.utils.progress import tqdm

    if positions.isna().any():
        # NaN != NaN, so orderings holding NaN could never be told apart.
        raise ValueError("positions must not contain NaN; use 0 for flat bars")

    if force_uniqueness:
        # Distinct orderings = multinomial coefficient; stop once it reaches n.
        _, counts = np.unique(positions.to_numpy(), return_counts=True)
        distinct, remaining = 1, len(positions)
        for c in counts:
            distinct *= math.comb(remaining, int(c))
            remaining -= int(c)
            if distinct >= n:
                break
        if distinct < n:
            raise ValueError(
                f"positions have only {distinct} distinct orderings, fewer than n={n}; "
                "reduce n or pass force_uniqueness=False"
            )

    rng = np.random.default_rng(random_state)

    seen_perms = set() if force_uniqueness else None
    pfs = []
    count = 0
    pbar = tqdm(total=n) if progress_bar else None

    while count < n:
        perm = rng.permutation(positions.to_numpy())
        if seen_perms is not None:
            key = tuple(perm)
            if key in seen_perms:
                continue
            seen_perms.add(key)

        returns_perm = rets * perm
        pfs.append(profit_factor(returns_perm))
        count += 1
        if pbar:
            pbar.update(1)

    if pbar:
        pbar.close()

    return pd.Series(sorted(pfs), name="pf_permuted")


def max_log_drawdown(returns: np.ndarray, as_percentage: bool = False) -> float:
    """
    Maximum drawdown on a sequence of log returns.

    Vectorized single-pass equivalent of BOOTDD.CPP's drawdown(): cumulates
    returns, tracks the running peak of the cumulative sum (starting from
    0.0, so a monotonically declining series is still measured as a drawdown
    from bar one), and returns the largest peak-to-trough drop
    (BOOTDD.CPP drawdown()).

    Args:
        returns (np.ndarray): Log returns.
        as_percentage (bool, optional): Convert the log-domain drawdown to a
            percent-of-peak value.
            Defaults to False (returns the raw log-domain drawdown, >= 0).

    Returns:
        float: Maximum drawdown. In log units if as_percentage is False,
        otherwise as a percentage (e.g. 25.0 for a 25% drawdown). NaN for
        empty input.
    """
    if len(returns) == 0:
        return np.nan
    cumsum = np.cumsum(returns)
    # Peak starts at 0.0 so a series that never makes a new high is still
    # measured as a drawdown from bar one.
    peaks = np.maximum.accumulate(np.concatenate(([0.0], cumsum)))[1:]
    dd = (peaks - cumsum).max()

    if as_percentage:
        return 100.0 * (1.0 - np.exp(-dd))

    return dd


def drawdown_fractile(
    returns: np.ndarray,
    n_trades: int,
    n_reps: int = 1_000,
    fractile: float = 0.90,
    random_state: int | None = None,
) -> float:
    """
    Monte-Carlo estimate of a fractile of maximum log-drawdowns over a period
    of `n_trades` returns.

    For each of `n_reps` replications, draws `n_trades` returns with
    replacement from `returns` and computes the resulting max log-drawdown.
    The `fractile` of this distribution is then read off the sorted
    replications (OOTDD.CPP drawdown_fractile()).

    Args:
        returns (np.ndarray): Out-of-sample log returns.
        n_trades (int): Length of the drawdown window (number of returns
            sampled per replication). Need not be <= len(returns), since
            sampling is with replacement.
        n_reps (int, optional): Number of Monte-Carlo replications. Defaults to 1000.
        fractile (float, optional): Desired cumulative probability in (0, 1). Defaults to 0.90.
        random_state (int | None, optional): Random seed for reproducibility. Defaults to None.

    Returns:
        float: Estimated fractile of max log-drawdown, in log-return units.
        Convert to percent with 100 * (1 - exp(-dd_log)).
    """
    if not 0.0 < fractile < 1.0:
        raise ValueError("fractile must be in (0, 1)")
    if n_trades <= 0:
        raise ValueError("n_trades must be > 0")

    dd_vals = bootstrap_drawdowns(
        returns, n_draws=n_trades, n_reps=n_reps, random_state=random_state
    )

    dd_vals.sort()  # in-place ascending
    k = int(np.floor(fractile * (n_reps + 1))) - 1
    k = min(max(k, 0), n_reps - 1)  # clamp
    return dd_vals[k]


def _threshold_frame(
    x: np.ndarray, min_trades: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort order of `x` and the valid long (above) and short (below) threshold
    positions in that order, as `_opt_threshold` scans them."""
    n = len(x)
    sort_idx = np.argsort(x, kind="stable")
    sorted_x = x[sort_idx]

    # valid threshold positions: first index of each unique signal value
    changes = np.zeros(n, dtype=bool)
    changes[1:] = sorted_x[1:] != sorted_x[:-1]
    positions = np.arange(n)
    above_idx = np.where(changes & (n - positions >= min_trades))[0]
    below_idx = np.where(changes & (positions >= min_trades))[0]
    return sort_idx, above_idx, below_idx


def _best_threshold_pfs(
    batch: np.ndarray, above_idx: np.ndarray, below_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Best long and short profit factors for each row of `batch` (returns in
    signal-sorted order), matching `_opt_threshold`'s scan."""
    # cumulative wins (positive returns) and losses (|negative returns|)
    pos_cum = np.cumsum(np.maximum(batch, 0.0), axis=1)
    neg_cum = np.cumsum(np.maximum(-batch, 0.0), axis=1)
    total_pos = pos_cum[:, -1]
    total_neg = neg_cum[:, -1]

    # best above (long) PF — baseline is pf_all (threshold at minimum)
    pf_all = total_pos / (total_neg + 1e-30)
    if above_idx.size:
        w = total_pos[:, None] - pos_cum[:, above_idx - 1]
        l = total_neg[:, None] - neg_cum[:, above_idx - 1]
        best_above = np.maximum((w / (l + 1e-30)).max(axis=1), pf_all)
    else:
        best_above = pf_all

    # best below (short) PF — no baseline (starts at -1)
    if below_idx.size:
        w = neg_cum[:, below_idx - 1]
        l = pos_cum[:, below_idx - 1]
        best_below = (w / (l + 1e-30)).max(axis=1)
    else:
        best_below = np.full(len(batch), -1.0)

    return best_above, best_below


def mcpt_threshold(
    signals: pd.Series | np.ndarray,
    rets: pd.Series | np.ndarray,
    min_trades: int = 30,
    n_reps: int = 1000,
    random_state: int | None = None,
    progress_bar: bool = True,
) -> dict:
    """
    Return-permutation MCPT for threshold-optimized profit factor
    (opt_MCPT).

    Tests whether the optimal long/short profit factors found by
    opt_threshold could have been achieved by luck alone, by shuffling
    returns while keeping signals fixed and re-optimizing each time.

    Each permutation repeats the whole real-data procedure, including the
    choice of signal direction: the signal is flipped whenever its Spearman
    correlation with the permuted returns is negative. Holding the real-data
    direction fixed would bias the p-values downward. Rows where either input
    is NaN are dropped first.

    Args:
        signals: Indicator values (any correlation direction).
        rets: Next-bar log returns aligned with signals.
        min_trades: Minimum trades per side (passed to _opt_threshold).
        n_reps: Total replications including the unpermuted run.
        random_state: Random seed for reproducibility.
        progress_bar: Show tqdm progress bar.

    Returns:
        dict with all keys from opt_threshold plus:
            pval_long  – P(permuted long PF >= original)
            pval_short – P(permuted short PF >= original)
            pval_best  – P(permuted best-of >= original best-of)
    """
    from qkit.utils.progress import tqdm

    signals_arr = np.asarray(signals, dtype=float)
    rets_arr = np.asarray(rets, dtype=float)

    if n_reps < 2:
        raise ValueError("n_reps must be >= 2")

    keep = ~(np.isnan(signals_arr) | np.isnan(rets_arr))
    signals_arr, rets_arr = signals_arr[keep], rets_arr[keep]
    n = len(signals_arr)

    rho = spearmanr(signals_arr, rets_arr).correlation
    flipped = bool(rho < 0)
    oriented = -signals_arr if flipped else signals_arr

    # --- original (unpermuted) optimization ----------------------------------
    orig = _opt_threshold(oriented, rets_arr, min_trades=min_trades)
    pf_long_orig = orig["pf_above"]
    pf_short_orig = orig["pf_below"]
    best_orig = max(pf_long_orig, pf_short_orig)

    sign = -1 if flipped else 1
    result = {
        "pf_all": orig["pf_all"],
        "rho": rho,
        "long_thresh": sign * orig["above_thresh"],
        "pf_long": pf_long_orig,
        "n_long": orig["n_above"],
        "short_thresh": sign * orig["below_thresh"],
        "pf_short": pf_short_orig,
        "n_short": orig["n_below"],
    }

    # --- fixed sort orders for both orientations of the signal ---------------
    # Each permutation repeats the real-data procedure: orient the signal by the
    # sign of its rank correlation with the permuted returns, then optimize.
    frames = (
        _threshold_frame(signals_arr, min_trades),
        _threshold_frame(-signals_arr, min_trades),
    )
    sig_rank = rankdata(signals_arr)
    sig_rank -= sig_rank.mean()
    ret_rank = rankdata(rets_arr)

    # --- vectorised permutation loop -----------------------------------------
    rng = np.random.default_rng(random_state)
    long_count = short_count = best_count = 1  # (k+1)/(m+1)
    n_perm = n_reps - 1
    batch_size = max(1, min(1024, 2_000_000 // max(n, 1)))

    pbar = tqdm(total=n_perm, disable=not progress_bar, desc="mcpt_threshold")

    for start in range(0, n_perm, batch_size):
        batch_n = min(batch_size, n_perm - start)

        perm = np.tile(np.arange(n), (batch_n, 1))
        rng.permuted(perm, axis=1, out=perm)

        # Spearman sign of each permutation: ranks are exact half-integers, so
        # the sign of the centered dot product is exact.
        neg = (ret_rank[perm] @ sig_rank) < 0

        best_above = np.empty(batch_n)
        best_below = np.empty(batch_n)
        for (sort_idx, above_idx, below_idx), rows in ((frames[0], ~neg), (frames[1], neg)):
            if rows.any():
                batch = rets_arr[perm[rows][:, sort_idx]]
                best_above[rows], best_below[rows] = _best_threshold_pfs(
                    batch, above_idx, below_idx
                )

        long_count += int((best_above >= pf_long_orig).sum())
        short_count += int((best_below >= pf_short_orig).sum())
        best_count += int((np.maximum(best_above, best_below) >= best_orig).sum())

        pbar.update(batch_n)

    pbar.close()

    result["pval_long"] = long_count / n_reps
    result["pval_short"] = short_count / n_reps
    result["pval_best"] = best_count / n_reps

    return result
