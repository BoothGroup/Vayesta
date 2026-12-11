"""Runs the examples in the directory `examples` of the repository.

The examples take too long for the default test run. Run them with

    pytest vayesta/tests/test_examples.py -m veryslow

and select a part of them with e.g. ``-k dmet``, or run them in parallel with ``-n <workers>`` (pytest-xdist).
"""

from pathlib import Path

import pytest

from vayesta.tests.common import run_python

EXAMPLES_DIR = Path(__file__).parents[2] / "examples"
# Empty if Vayesta is installed without the examples; the test is then skipped
EXAMPLES = sorted(EXAMPLES_DIR.rglob("*.py"))


@pytest.mark.veryslow
@pytest.mark.parametrize("example", EXAMPLES, ids=lambda path: path.relative_to(EXAMPLES_DIR).as_posix())
def test_example(example, tmp_path):
    # In a new directory, since the examples write files to the working directory
    result = run_python([str(example)], cwd=tmp_path)
    # The traceback is at the end of stderr, after the output of Vayesta
    assert result.returncode == 0, "\n".join(result.stderr.splitlines()[-30:])
