import numpy as np
import pytest

from vayesta.tests import common
from vayesta.tests.common import assert_allclose


def test_assert_allclose_within_tolerance() -> None:
    a = np.random.rand(3, 4)
    assert_allclose(a, a + 0.5 * common.ALLCLOSE_ATOL)


def test_assert_allclose_error_message() -> None:
    with pytest.raises(AssertionError, match="High precision"):
        assert_allclose(np.ones(3), np.ones(3) + 2 * common.ALLCLOSE_ATOL)


def test_assert_allclose_tolerances() -> None:
    assert_allclose(1.0, 1.1, atol=0.2)
    assert_allclose(1.0, 1.1, rtol=0.2)
    with pytest.raises(AssertionError):
        assert_allclose(1.0, 1.1, atol=0.05)


def test_assert_allclose_nested() -> None:
    a, b = np.random.rand(3, 4), np.random.rand(4, 5)
    assert_allclose([[a, a], b], [[a, a], b])
    assert_allclose((a, b), [a, b])
    with pytest.raises(AssertionError):
        assert_allclose((a, b), (a, b + 1))


def test_assert_allclose_length_mismatch() -> None:
    a = np.random.rand(3)
    with pytest.raises(AssertionError, match="Length mismatch"):
        assert_allclose([a, a], [a])
    with pytest.raises(AssertionError, match="Length mismatch"):
        assert_allclose([a], [a, a])


def test_testcase_tolerances() -> None:
    """`TestCase.assertAllclose` uses the tolerances of the (sub)class."""

    class Loose(common.TestCase):
        allclose_atol = 0.2

    common.TestCase().assertAllclose(1.0, 1.0 + 0.5 * common.ALLCLOSE_ATOL)
    with pytest.raises(AssertionError):
        common.TestCase().assertAllclose(1.0, 1.1)
    Loose().assertAllclose(1.0, 1.1)
    with pytest.raises(AssertionError):
        Loose().assertAllclose(1.0, 1.1, atol=0.05)
