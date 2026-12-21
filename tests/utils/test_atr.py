import numpy as np
import pandas as pd
import pytest

from qkit.utils.atr import atr_log


@pytest.fixture
def hlc():
    close = np.array([100.0, 105.0, 110.0])
    high = np.array([101.0, 107.0, 112.0])
    low = np.array([99.0, 103.0, 108.0])
    return high, low, close


def test_warmup_length(hlc):
    high, low, close = hlc
    result = atr_log(high, low, close, window=2)
    assert result.iloc[:2].isna().all()
    assert np.isfinite(result.iloc[2])


def test_reference_value(hlc):
    high, low, close = hlc
    result = atr_log(high, low, close, window=2)

    ratio1 = max(high[1] / low[1], high[1] / close[0], close[0] / low[1])
    ratio2 = max(high[2] / low[2], high[2] / close[1], close[1] / low[2])
    expected = np.mean([np.log(ratio1), np.log(ratio2)])

    assert result.iloc[2] == pytest.approx(expected)


def test_returns_series_with_default_index(hlc):
    high, low, close = hlc
    result = atr_log(high, low, close, window=2)
    assert isinstance(result, pd.Series)
