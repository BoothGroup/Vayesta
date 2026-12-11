import logging
import os
import subprocess
import sys
from pathlib import Path

import vayesta


def test_standard_log_levels_unchanged():
    assert logging.getLevelName(logging.WARNING) == "WARNING"
    assert logging.getLevelName("WARNING") == logging.WARNING
    assert logging.FATAL == logging.CRITICAL
    assert logging.getLevelName("FATAL") == logging.CRITICAL


def test_other_logger_levelnames():
    records = []

    class Handler(logging.Handler):
        def emit(self, record):
            records.append(record)

    other = logging.getLogger("test_import_side_effects.other")
    handler = Handler()
    other.addHandler(handler)
    try:
        other.warning("a warning")
        other.fatal("a fatal error")
    finally:
        other.removeHandler(handler)
    assert [(r.levelno, r.levelname) for r in records] == [(logging.WARNING, "WARNING"), (logging.CRITICAL, "CRITICAL")]


def test_deprecated_logged_once_as_warning():
    records = []

    class Handler(logging.Handler):
        def emit(self, record):
            records.append(record)

    log = logging.getLogger("test_import_side_effects.deprecated")
    handler = Handler()
    log.addHandler(handler)
    try:
        log.deprecated("this is deprecated")
        log.deprecated("this is deprecated")
    finally:
        log.removeHandler(handler)
    assert [(r.levelno, r.levelname) for r in records] == [(logging.WARNING, "WARNING")]


def test_get_git_hash_without_git(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert vayesta.get_git_hash(str(tmp_path)) == "<Not Found>"


def run_python(args, cwd):
    """Run Python in a new process, which imports the same Vayesta as the tests."""
    pythonpath = [str(Path(vayesta.__file__).parent.parent), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, pythonpath))}
    env.pop("VAYESTA_MPI", None)
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True)


def test_import_sets_up_no_output(tmp_path):
    """Importing Vayesta adds no handlers and creates no files, also when Vayesta's command line options are given."""
    code = (
        "import vayesta\n"
        "assert not vayesta._is_setup\n"
        "assert vayesta._handlers == []\n"
        "vayesta.log.warning('warning before setup')\n"
    )
    result = run_python(["-c", code, "--log", "job", "-o", "out"], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert "warning before setup" not in result.stderr
    assert "Vayesta" not in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_import_with_mpi_option(tmp_path):
    """--no-mpi is applied and reported for the importing line, also with an invalid option for the output."""
    script = tmp_path / "job.py"
    script.write_text("\nimport vayesta.ewf\nassert not vayesta.mpi\nassert not vayesta._is_setup\n")
    result = run_python([str(script), "--no-mpi", "--log-level", "debug"], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "job.py:2: FutureWarning: The command line options --mpi and --no-mpi are deprecated" in result.stderr
    assert "VAYESTA_MPI=0" in result.stderr
