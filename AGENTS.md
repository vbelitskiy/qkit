# AGENTS.md

Guidance for anyone, human or AI tool, changing this repository.

## Project

`qkit` is a Python package of price-based indicators and of the Monte Carlo permutation and
bootstrap procedures used to validate trading systems, based on books by Timothy Masters
(see `README.md`). It is an independent implementation: do not add text or code from the
books.

## Layout

```
qkit/
├── indicators/   # indicators grouped by family (trend, deviation, volatility, volume, ...)
├── algos/        # permutation, bootstrap, threshold optimization, indicator screening
├── metrics/      # performance and risk metrics
└── utils/        # internal helpers, not public API
tests/            # mirrors the qkit/ layout
examples/         # worked examples (notebooks)
```

## Setup and tests

```bash
pip install -e ".[test]"     # add ,progress for tqdm progress bars
# or the exact versions used for development:
pip install -r requirements-dev.txt && pip install -e . --no-deps
pytest
pip install -e ".[examples]"   # yfinance, matplotlib and jupyter, for examples/
```

Python 3.12+. The supported dependency range is the lower bounds in `pyproject.toml`
(numpy 2.4, pandas 3.0, scipy 1.15) up to the latest releases; pandas 2 is not supported.
`requirements-dev.txt` pins the exact versions used for development: regenerate it (the
command is in its header) only as a deliberate upgrade, after the suite passes on the new
versions. CI runs the oldest and the newest on every push and weekly.

## Conventions

- **Dependencies:** numpy, pandas and scipy only. `tqdm` is optional and must be imported
  through `qkit.utils.progress`, never directly. Do not add other required dependencies.
- **Inputs and outputs:** indicators and metrics accept a `pd.Series` or `np.ndarray` and
  return the same type (use `match_input` / `to_series` from `qkit.utils.wrap`). Never take a
  `pd.DataFrame` as the primary input. The documented exceptions are the cross-sectional
  indicators in `indicators/multi.py` and the permutation functions that work on panels.
- **Warm-up:** undefined leading values are `NaN`, not a neutral fill value.
- **Structure:** group related functions in one module by family or theme, not one file per
  function. Keep `utils/` internal.
- **Naming:** when adding to a group of related functions, follow the existing prefix and
  naming pattern.
- **Prefer pandas/numpy built-ins** (`rank`, `quantile`, `median`, vectorized operations)
  over hand-written loops.
- **Docstrings:** state the inputs, output, NaN warm-up and edge cases, and name the original
  routine the function follows (for example `COMP_VAR.CPP`). Match the docstring style of the
  surrounding module.
- **Randomness:** every stochastic function takes a `random_state` argument and must be
  deterministic for a given value.
- **pandas compatibility:** do not write into arrays returned by `.to_numpy()` without
  `copy=True` (read-only under pandas 3), and avoid `inplace=True`.

## Testing

Tests mirror the package layout. Exact correctness cannot always be checked against an
independent reference, so apply as many of these tiers as are practical for each function:

1. **Sanity (always):** output shape and dtype, NaN warm-up length, edge cases (empty input,
   `window > len(series)`).
2. **Reference values:** worked numerical examples from the source material, or a
   cross-check against an established implementation.
3. **Regression:** once a function is reviewed, snapshot its output on a small fixed sample
   so refactors cannot change behavior silently.
4. **Permutation and statistical procedures:** test determinism under a fixed seed and
   structural invariants (bounds, expected behavior under permutation), not exact values.

Do not write tests for code that does not exist yet.

Any warning fails the suite (`filterwarnings = ["error"]` in `pyproject.toml`), so
deprecations in numpy, pandas and scipy surface as failures. Fix the cause. Silence a
warning only in a test that triggers it on purpose (`pytest.warns` or
`@pytest.mark.filterwarnings`), never for the whole suite.

## Data

The repository does not commit market data. Examples download a small sample with
`yfinance` and display only a subset. Do not commit data files, in particular licensed or
redistribution-restricted ones.
