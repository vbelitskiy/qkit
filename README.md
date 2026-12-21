# qkit

[![tests](https://github.com/vbelitskiy/qkit/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/vbelitskiy/qkit/actions/workflows/test.yml)

Python implementations of price-based indicators and of tests that shuffle or resample market data thousands of times to check whether a trading system's results could be luck: the unglamorous but essential part of algorithmic trading research. Built on numpy, pandas and scipy, with no other required dependencies. Based on the books of Timothy Masters (see [Background and sources](#background-and-sources)).

Main ideas:

- **Indicator quality beats model sophistication.** Masters argues that a good indicator
  with a simple model tends to beat a poor one fed to a fancy model.
- **A backtest is one draw, not a result.** Every shuffle (permutation) test here asks the
  same question: if the signal and the returns were paired at random, how often would that
  do as well as the real thing?
- **Anything you tune must sit inside the shuffle loop.** A cutoff picked once on the data
  and then reused makes the result look better than it is. Picking the best of many
  candidates flatters the result in the same way.

## Example: is a tuned cutoff real?

Tune an RSI cutoff on made-up random prices, where no edge exists by construction.
The result on the data it was tuned on looks like an edge; the shuffle test shows it is not.

```python
import numpy as np
import pandas as pd

from qkit.algos.permutation import mcpt_threshold
from qkit.indicators.trend import rsi

rng = np.random.default_rng(0)
close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2500))))  # random walk

signal = rsi(close, period=2)
next_ret = np.log(close).diff().shift(-1)  # next-bar log return
ok = signal.notna() & next_ret.notna()

res = mcpt_threshold(signal[ok], next_ret[ok], min_trades=30, n_reps=1000, random_state=1)
print(res["pf_long"], res["pval_long"])    # 1.28  0.52
print(res["pf_short"], res["pval_short"])  # 1.35  0.70
print(res["pval_best"])                    # 0.85
```

Profit factors of 1.28 and 1.35 look attractive, but the cutoff was searched for. Repeating
that search on shuffled returns produces results this good about half the time or more.
A p-value (`pval_*`) is the share of shuffled runs that score at least as well as the real
one; a small value, such as 0.05 or less, would suggest a real edge. `pval_best` also allows
for the fact that we kept the better of the two sides.

More examples in [`examples/`](examples/):

- [01-permuting-bars.ipynb](examples/01-permuting-bars.ipynb) — Build shuffled market histories (`price_permute`, `bar_permute`, `session_permute`) that keep the drift, volatility, gaps, and relationships between markets while scrambling the order of events.
- [02-threshold-search.ipynb](examples/02-threshold-search.ipynb) — Search every long and short entry cutoff in a single pass with `opt_threshold`, and compare it against a grid search on one and two indicators.
- [03-overfit-test-in-sample.ipynb](examples/03-overfit-test-in-sample.ipynb) — Check whether a rule fitted on past data is just luck, before using up your untouched test data, by repeating the full cutoff search on shuffled price histories.
- [04-oos-test.ipynb](examples/04-oos-test.ipynb) — Score a finished rule on data it has never seen, shuffling only the test window to measure how often luck alone would do as well.
- [05-screening-many-indicators.ipynb](examples/05-screening-many-indicators.ipynb) — Screen a list of candidate indicators with `evaluate_indicators`, comparing a p-value for each indicator alone with one that allows for picking the best of the list.
- [06-bootstrap-mean-and-drawdown.ipynb](examples/06-bootstrap-mean-and-drawdown.ipynb) — Put a likely range on the average return over unseen data (BCa bootstrap) and estimate realistic ranges for the yearly worst loss before going live.
- [07-superiority-test.ipynb](examples/07-superiority-test.ipynb) — Test with `superiority` whether the best-looking candidate among competing indicators or lookbacks really beats a typical one on unseen data.
- [08-holding-period-test.ipynb](examples/08-holding-period-test.ipynb) — Compare candidate holding periods with `superiority`, and show why the market's general upward trend must be removed first so that long holds do not win by default.

## What is inside

| Package | Contents |
|---|---|
| `qkit.indicators` | 40+ indicators by family: trend (RSI, MACD, PPO, ADX, Aroon, stochastic, ...), deviation (close-minus-MA, polynomial deviation), volatility (ATR, variance ratio, price change oscillator), volume (OBV, intraday intensity, volume momentum, ...), information (rolling entropy, rolling mutual information), Follow-Through Index, and indicators that compare two markets or many markets at once (absorption ratio, Mahalanobis distance, ...) |
| `qkit.algos` | Shuffling of prices and bars (`price_permute`, `bar_permute`, `session_permute`), permutation tests (`mcpt`, `mcpt_threshold`), BCa bootstrap confidence bounds, bootstrapped drawdown ranges, cutoff search and indicator screening, tests of whether the best candidate really beats the rest |
| `qkit.metrics` | CAGR, Sharpe ratio, profit factor, max/average/top drawdowns, period return tables, entropy |

Indicators and metrics accept a `pd.Series` or `np.ndarray` and return the same type. The first bars, which lack enough history, are `NaN`.

Docstrings name the original C++ routine each function follows (for example `COMP_VAR.CPP`).

## Background and sources

This package follows the books below. Masters is the author of all three, and Aronson co-wrote the third:

- T. Masters, *Statistically Sound Indicators for Financial Market Prediction: Algorithms in C++*, 2nd ed., 2020.
- T. Masters, *Permutation and Randomization Tests for Trading System Development: Algorithms in C++*, 3rd ed., 2020.
- D. Aronson, T. Masters, *Statistically Sound Machine Learning for Algorithmic Trading of Financial Instruments*, 1.20 ed., 2013.

They cover indicator construction, checking trading systems with shuffled and resampled data, and applying those checks to machine learning models, in more depth than most other books on the subject. Timothy Masters' website is [timothymasters.info](https://www.timothymasters.info).

This repository is a companion to the books, not a replacement for them. The books explain the concepts, the reasoning and the pitfalls; this code implements the methods. Reading the originals is the best way to understand what happens inside these routines and why.

Many indicators here follow the books' versions, which differ from the formulas commonly found online in how values are scaled, how many past bars are used, and how outliers are handled. If a value looks unfamiliar next to a website's version, the book explains which variant is used and why.

The books present C++ code written for a Windows environment, which can be a barrier for readers more comfortable with other toolchains. This repository re-implements the methods in Python on top of numpy, pandas and scipy, so the focus stays on the ideas rather than on low-level details.

## Install and test

```bash
git clone https://github.com/vbelitskiy/qkit.git && cd qkit
pip install -e ".[test]"      # or: uv sync --extra test
pytest
```

To test with the exact versions used for development, install from `requirements-dev.txt`
instead: `pip install -r requirements-dev.txt && pip install -e . --no-deps`.

The examples need extra packages (`yfinance`, `matplotlib`, `jupyter`):
`pip install -e ".[examples]"`.

Requires Python 3.12 or later, numpy 2.4, pandas 3.0 and scipy 1.15 or later; pandas 2 is
not supported. `tqdm` is optional (`pip install -e ".[progress]"`): with it, long permutation
runs show a progress bar, without it they run silently.

The suite has 459 tests. It checks the `NaN` stretch at the start of each output and edge
cases, reference values from the source material where available, that results repeat with
a fixed random seed, and statistical properties of the permutation procedures. Any warning
fails it, so a deprecation in a new numpy, pandas or scipy release shows up before the
removal breaks anything. It passes on the oldest supported dependencies (numpy 2.4,
pandas 3.0, scipy 1.15) and on current releases (numpy 2.5, pandas 3.1, scipy 1.18).


## Disclaimer

- Independent implementations: this repo contains no text or code from the books.
- No affiliation to or endorsement by Timothy Masters or David Aronson.
- Not investment advice. The package is a research and learning tool.
- Reasonable effort has been made to keep code error free, but nothing is perfect. Use at your own risk.
