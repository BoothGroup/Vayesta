import os
import subprocess
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

# Default tolerances of assert_allclose. The absolute tolerance has to cover the convergence thresholds of the
# solvers (typically 1e-8) and the precision of the stored reference values; a tighter value makes many tests
# platform dependent.
ALLCLOSE_ATOL = 1e-7
ALLCLOSE_RTOL = 1e-8


class temporary_seed:
    def __init__(self, seed):
        self.seed, self.state = seed, None

    def __enter__(self):
        self.state = np.random.get_state()
        np.random.seed(self.seed)

    def __exit__(self, *args):
        np.random.set_state(self.state)


def run_python(args: Sequence[str], cwd: str | os.PathLike[str]) -> subprocess.CompletedProcess[str]:
    """Run Python in a new process, which imports the same Vayesta as the tests.

    Parameters
    ----------
    args : sequence of str
        Command line arguments of the Python interpreter, e.g. the path of a script and its arguments.
    cwd : str or os.PathLike
        Working directory of the process.

    Returns
    -------
    result : subprocess.CompletedProcess
        Result of the process, with the return code and the captured stdout and stderr as text.
    """
    pythonpath = [str(Path(__file__).parents[2]), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, pythonpath))}
    env.pop("VAYESTA_MPI", None)
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True)


def assert_allclose(
    actual: ArrayLike, desired: ArrayLike, rtol: float = ALLCLOSE_RTOL, atol: float = ALLCLOSE_ATOL, **kwargs: Any
) -> None:
    """Assert that two arrays, or two (nested) tuples or lists of arrays, are equal within the tolerances.

    Wraps :func:`numpy.testing.assert_allclose`, with default tolerances suited to Vayesta's tests, and adds the
    values in full precision to the error message.

    Parameters
    ----------
    actual : array_like, or tuple or list of array_like
        Array(s) obtained.
    desired : array_like, or tuple or list of array_like
        Array(s) expected. Tuples and lists must have the same length as in `actual`.
    rtol : float, optional
        Relative tolerance. Default: ``ALLCLOSE_RTOL``.
    atol : float, optional
        Absolute tolerance. Default: ``ALLCLOSE_ATOL``.
    **kwargs
        Further arguments of :func:`numpy.testing.assert_allclose`.

    Raises
    ------
    AssertionError
        If the arrays are not equal within the tolerances, or tuples or lists differ in length.
    """
    # Compare multiple pairs of arrays:
    if isinstance(actual, (tuple, list)):
        if len(actual) != len(desired):
            raise AssertionError(f"Length mismatch: {len(actual)} (actual) != {len(desired)} (desired)")
        for actual_i, desired_i in zip(actual, desired):
            assert_allclose(actual_i, desired_i, rtol=rtol, atol=atol, **kwargs)
        return
    # Compare single pair of arrays:
    try:
        np.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol, **kwargs)
    except AssertionError as e:
        # Add higher precision output:
        message = e.args[0]
        args = e.args[1:]
        message += "\nHigh precision:\n x: %r\n y: %r" % (actual, desired)
        e.args = (message, *args)
        raise


class TestCase(unittest.TestCase):
    """Legacy base class of Vayesta's tests. New tests are plain pytest functions, see CONTRIBUTING.md."""

    # Default tolerances of assertAllclose. Subclasses can override these attributes.
    allclose_atol = ALLCLOSE_ATOL
    allclose_rtol = ALLCLOSE_RTOL

    def assertAllclose(self, actual, desired, rtol=None, atol=None, **kwargs):
        # Resolve the defaults at call time, such that subclasses can override the class attributes:
        if rtol is None:
            rtol = self.allclose_rtol
        if atol is None:
            atol = self.allclose_atol
        assert_allclose(actual, desired, rtol=rtol, atol=atol, **kwargs)
