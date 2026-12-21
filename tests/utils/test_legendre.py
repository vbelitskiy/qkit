import numpy as np
import pytest

from qkit.utils.legendre import legendre_3


@pytest.mark.parametrize("n", [4, 5, 20, 100])
def test_unit_norm(n):
    for c in legendre_3(n):
        assert np.sum(c**2) == pytest.approx(1.0)


@pytest.mark.parametrize("n", [4, 5, 20, 100])
def test_c2_and_c3_are_centered(n):
    _, c2, c3 = legendre_3(n)
    assert np.mean(c2) == pytest.approx(0.0, abs=1e-12)
    assert np.mean(c3) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("n", [4, 5, 20, 100])
def test_mutually_orthogonal(n):
    c1, c2, c3 = legendre_3(n)
    assert np.dot(c1, c2) == pytest.approx(0.0, abs=1e-10)
    assert np.dot(c1, c3) == pytest.approx(0.0, abs=1e-10)
    assert np.dot(c2, c3) == pytest.approx(0.0, abs=1e-10)


def test_c1_is_linear_and_antisymmetric():
    c1, _, _ = legendre_3(5)
    assert np.all(np.diff(c1) > 0)
    assert c1 == pytest.approx(-c1[::-1])


def test_shapes():
    for c in legendre_3(7):
        assert c.shape == (7,)
