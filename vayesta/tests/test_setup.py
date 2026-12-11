import argparse
import io
import logging
import sys
import warnings

import pyscf.df
import pyscf.scf
import pytest

import vayesta
import vayesta.core.foldscf
import vayesta.dmet
import vayesta.edmet
import vayesta.ewf
import vayesta.lattmod
import vayesta.rpa
from vayesta.core import cmdargs
from vayesta.misc.counterpoise import make_cp_mol
from vayesta.misc.cubefile import CubeFile
from vayesta.mpi.scf import gdf_with_mpi, scf_with_mpi
from vayesta.tests import testsystems


@pytest.fixture
def restore_logging():
    """Restore the handlers and level of the Vayesta logger after the test."""
    handlers = vayesta.log.handlers[:]
    tracked = vayesta._handlers[:]
    errhandler = vayesta.errhandler
    level = vayesta.log.level
    yield
    for hdl in vayesta.log.handlers[:]:
        if hdl not in handlers:
            vayesta.log.removeHandler(hdl)
            hdl.close()
    for hdl in handlers:
        if hdl not in vayesta.log.handlers:
            vayesta.log.addHandler(hdl)
    vayesta._handlers[:] = tracked
    vayesta.errhandler = errhandler
    vayesta.log.setLevel(level)


def test_setup_files(tmp_path, restore_logging):
    vayesta.setup(
        log_level=logging.INFO,
        logfile="log.txt",
        errfile="err.txt",
        quiet=True,
        output_dir=str(tmp_path),
        log_info=False,
    )
    vayesta.log.info("info message")
    vayesta.log.warning("warning message")
    for hdl in vayesta._handlers:
        hdl.flush()
    log = (tmp_path / "log.txt").read_text()
    assert "info message" in log
    assert "warning message" in log
    # The error log only contains warnings and above
    err = (tmp_path / "err.txt").read_text()
    assert "info message" not in err
    assert "warning message" in err


def test_setup_replaces_handlers(tmp_path, restore_logging):
    vayesta.setup(logfile="log1.txt", errfile=False, quiet=False, output_dir=str(tmp_path), log_info=False)
    first = vayesta._handlers[:]
    assert len(first) == 3
    vayesta.setup(logfile=False, errfile=False, quiet=True, output_dir=str(tmp_path), log_info=False)
    assert vayesta._handlers == []
    assert vayesta.errhandler is None
    assert not any(hdl in vayesta.log.handlers for hdl in first)
    # The NullHandler is kept
    assert any(isinstance(hdl, logging.NullHandler) for hdl in vayesta.log.handlers)


def test_setup_level(restore_logging):
    vayesta.setup(log_level=logging.DEBUG, logfile=False, errfile=False, quiet=True, log_info=False)
    assert vayesta.log.level == logging.DEBUG


def test_setup_none_is_default(monkeypatch, tmp_path, restore_logging):
    monkeypatch.chdir(tmp_path)
    vayesta.setup(log_level=logging.DEBUG, logfile=False, errfile=False, errfile_level=40, quiet=True, log_info=False)
    vayesta.setup(
        log_level=None, logfile=None, errfile=None, errfile_level=None, quiet=None, output_dir=None, log_info=False
    )
    assert vayesta.log.level == logging.INFO
    # stderr, stdout, log file and error log file
    assert len(vayesta._handlers) == 4
    assert vayesta.errhandler is not None
    assert vayesta.errhandler.level == logging.WARNING
    vayesta.log.warning("a warning")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["verr.txt", "vlog.txt"]


def test_setup_disabled(capsys, caplog, restore_logging):
    vayesta.setup(logfile=False, errfile=False, quiet=True, log_info=False)
    assert vayesta._handlers == []
    with caplog.at_level(logging.WARNING):
        vayesta.log.warning("a warning")
    # Nothing is logged to the terminal, but the message reaches the handlers of the program
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    assert [r.getMessage() for r in caplog.records] == ["a warning"]


def test_setup_log_info(tmp_path, restore_logging):
    vayesta.setup(log_level=logging.DEBUG, logfile="log.txt", errfile=False, quiet=True, output_dir=str(tmp_path))
    for hdl in vayesta._handlers:
        hdl.flush()
    log = (tmp_path / "log.txt").read_text()
    assert "Vayesta version %s" % vayesta.__version__ in log
    assert "Required packages:" in log
    assert "Git hashes:" in log


def test_setup_log_info_level(tmp_path, restore_logging):
    vayesta.setup(log_level=logging.INFO, logfile="log.txt", errfile=False, quiet=True, output_dir=str(tmp_path))
    for hdl in vayesta._handlers:
        hdl.flush()
    log = (tmp_path / "log.txt").read_text()
    # Only the version is logged at INFO level
    assert "Vayesta version" in log
    assert "Required packages:" not in log


def test_info():
    info = vayesta.info()
    assert info.startswith("Vayesta version %s" % vayesta.__version__)
    for line in ("Required packages:", "Optional packages:", "Git hashes:", "System:", "OMP_NUM_THREADS="):
        assert line in info
    # The git hash lines are always present, also for packages that are not installed
    for name in ("Vayesta:", "PySCF:", "Dyson:", "EBCC:"):
        assert name in info
    assert "logo" not in info


def test_new_log_without_errfile(tmp_path, restore_logging):
    vayesta.setup(logfile=False, errfile=False, quiet=True, log_info=False)
    vayesta.new_log(str(tmp_path / "new.txt"))
    vayesta.log.info("in new log")
    for hdl in vayesta._handlers:
        hdl.flush()
    assert "in new log" in (tmp_path / "new.txt").read_text()
    # setup replaces the handler added by new_log
    vayesta.setup(logfile=False, errfile=False, quiet=True, log_info=False)
    assert vayesta._handlers == []


def test_system_info_with_percent(monkeypatch, tmp_path, capsys, restore_logging):
    monkeypatch.setenv("OMP_NUM_THREADS", "50%")
    vayesta.setup(log_level=logging.DEBUG, logfile="log.txt", errfile=False, quiet=True, output_dir=str(tmp_path))
    for hdl in vayesta._handlers:
        hdl.flush()
    assert "OMP_NUM_THREADS= 50%" in (tmp_path / "log.txt").read_text()
    assert "Logging error" not in capsys.readouterr().err


def test_system_info_not_collected_below_debug(monkeypatch, restore_logging):
    def fail():
        raise AssertionError("_system_info should not be called")

    monkeypatch.setattr(vayesta, "_system_info", fail)
    vayesta.setup(log_level=logging.INFO, logfile=False, errfile=False, quiet=True)


def test_new_log_keeps_other_handlers(tmp_path, restore_logging):
    vayesta.setup(logfile="old.txt", errfile=False, quiet=True, output_dir=str(tmp_path), log_info=False)
    (old,) = vayesta._handlers
    other = logging.StreamHandler(io.StringIO())
    vayesta.log.addHandler(other)
    # Open the old log file
    vayesta.log.warning("before new_log")
    assert old.stream is not None
    vayesta.new_log(str(tmp_path / "new.txt"))
    assert other in vayesta.log.handlers
    assert old not in vayesta.log.handlers
    # The replaced file handler is closed
    assert old.stream is None


def test_setup_failure_keeps_configuration(tmp_path, restore_logging):
    vayesta.setup(logfile="log.txt", errfile=False, quiet=True, output_dir=str(tmp_path), log_info=False)
    handlers = vayesta._handlers[:]
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    with pytest.raises(OSError):
        vayesta.setup(logfile="log.txt", errfile=False, quiet=True, output_dir=str(blocker / "sub"), log_info=False)
    assert vayesta._handlers == handlers
    assert all(hdl in vayesta.log.handlers for hdl in handlers)


@pytest.fixture
def not_setup(monkeypatch, tmp_path, restore_logging):
    """State before the output is set up, with the default command line `prog` and working directory `tmp_path`."""
    monkeypatch.setattr(vayesta, "_is_setup", False)
    monkeypatch.setattr(sys, "argv", ["prog"])
    monkeypatch.chdir(tmp_path)


def test_ensure_setup(tmp_path, not_setup):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vayesta._ensure_setup()
    assert vayesta._is_setup
    handlers = vayesta._handlers[:]
    # stderr, stdout, log file and error log file
    assert len(handlers) == 4
    assert vayesta.log.level == logging.INFO
    assert (tmp_path / "vlog.txt").exists()
    # Only the first call sets up the output
    vayesta._ensure_setup()
    assert vayesta._handlers == handlers


def test_ensure_setup_after_setup(monkeypatch, not_setup):
    vayesta.setup(log_level=logging.DEBUG, logfile=False, errfile=False, quiet=True, log_info=False)
    monkeypatch.setattr(sys, "argv", ["prog", "-q", "--log", "job"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vayesta._ensure_setup()
    assert vayesta._handlers == []
    assert vayesta.log.level == logging.DEBUG


def test_setup_ignores_command_line(monkeypatch, not_setup):
    monkeypatch.setattr(sys, "argv", ["prog", "-q", "-vv"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vayesta.setup(logfile=False, errfile=False, log_info=False)
    assert vayesta.log.level == logging.INFO
    # Terminal output, despite -q
    assert len(vayesta._handlers) == 2


def test_ensure_setup_command_line(monkeypatch, tmp_path, not_setup):
    argv = ["prog", "input", "-q", "--log", "job", "-vv", "-o", "out", "--errlog-level", "40", "--no-mpi", "-k"]
    monkeypatch.setattr(sys, "argv", argv[:])
    with pytest.warns(FutureWarning) as record:
        vayesta._ensure_setup()
    # Other warnings, e.g. a ResourceWarning for an object of an earlier test, are also recorded
    future_warnings = [w for w in record if issubclass(w.category, FutureWarning)]
    # --no-mpi is reported on import
    assert len(future_warnings) == 1
    message = str(future_warnings[0].message)
    assert "vayesta.setup(quiet=True, logfile='job', log_level=10, output_dir='out', errfile_level=40)" in message
    assert sys.argv == argv
    assert vayesta.log.level == logging.DEBUG
    # No terminal output
    assert all(isinstance(hdl, logging.FileHandler) for hdl in vayesta._handlers)
    assert vayesta.errhandler is not None
    assert vayesta.errhandler.level == 40
    vayesta.log.info("info message")
    for hdl in vayesta._handlers:
        hdl.flush()
    assert "info message" in (tmp_path / "out" / "job.txt").read_text()


def test_ensure_setup_invalid_command_line(monkeypatch, not_setup):
    monkeypatch.setattr(sys, "argv", ["prog", "--log-level", "debug"])
    with pytest.warns(FutureWarning, match="could not be parsed"):
        vayesta._ensure_setup()
    # Default output
    assert vayesta.log.level == logging.INFO
    assert len(vayesta._handlers) == 4


@pytest.mark.parametrize("option", [["-v"], ["--log-level", "debug"]], ids=["valid", "invalid"])
def test_ensure_setup_warning_as_error(monkeypatch, not_setup, option):
    monkeypatch.setattr(sys, "argv", ["prog", *option])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(FutureWarning):
            vayesta._ensure_setup()
        # The output was set up before the warning, such that the next call does not warn again
        assert vayesta._is_setup
        assert len(vayesta._handlers) == 4
        vayesta._ensure_setup()


@pytest.mark.parametrize(
    "code",
    ["vayesta._ensure_setup()", "vayesta.new_log('new.txt')", "vayesta.ewf.EWF(mf)", "vayesta.rpa.ssRPA(mf)"],
)
def test_warning_location(monkeypatch, tmp_path, not_setup, code):
    """The warning is attributed to the code that calls Vayesta, for any number of Vayesta functions in between."""
    monkeypatch.setattr(sys, "argv", ["prog", "-q"])
    filename = str(tmp_path / "job.py")
    script = compile("\n\n" + code, filename, "exec")
    with pytest.warns(FutureWarning, match="command line options are deprecated") as record:
        exec(script, {"vayesta": vayesta, "mf": testsystems.water_sto3g.rhf()})
    (warning,) = [w for w in record if "command line options" in str(w.message)]
    assert (warning.filename, warning.lineno) == (filename, 3)


def test_new_log_before_setup(tmp_path, not_setup):
    vayesta.new_log("new.txt")
    # The default output was set up first, so the new log file is kept
    vayesta._ensure_setup()
    vayesta.log.info("in new log")
    for hdl in vayesta._handlers:
        hdl.flush()
    assert "in new log" in (tmp_path / "new.txt").read_text()
    assert "in new log" not in (tmp_path / "vlog.txt").read_text()


def test_parse_cmd_args():
    assert cmdargs.parse_cmd_args([]) == {}
    assert cmdargs.parse_cmd_args(["input", "-q", "-k", "name", "-vv"]) == {"quiet": True, "log_level": 10}
    # Parsed by parse_mpi_option
    assert cmdargs.parse_cmd_args(["--mpi", "--no-mpi"]) == {}
    # --help is left to the program
    assert cmdargs.parse_cmd_args(["--help", "-h"]) == {}
    with pytest.raises(argparse.ArgumentError):
        cmdargs.parse_cmd_args(["--log-level", "debug"])
    with pytest.raises(argparse.ArgumentError):
        cmdargs.parse_cmd_args(["--log"])


def test_parse_cmd_args_default(monkeypatch):
    argv = ["prog", "-q"]
    monkeypatch.setattr(sys, "argv", argv[:])
    assert cmdargs.parse_cmd_args() == {"quiet": True}
    assert sys.argv == argv


def test_parse_mpi_option(monkeypatch):
    assert cmdargs.parse_mpi_option([]) is None
    assert cmdargs.parse_mpi_option(["input", "-q", "--mpi"]) is True
    assert cmdargs.parse_mpi_option(["--no-mpi"]) is False
    # Not affected by invalid options for the output
    assert cmdargs.parse_mpi_option(["--no-mpi", "--log-level", "debug", "--log"]) is False
    with pytest.raises(argparse.ArgumentError):
        cmdargs.parse_mpi_option(["--mpi=1"])
    monkeypatch.setattr(sys, "argv", ["prog", "--mpi"])
    assert cmdargs.parse_mpi_option() is True


def test_mpi_option(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "-q"])
    monkeypatch.delenv("VAYESTA_MPI", raising=False)
    assert vayesta._mpi_option() is None
    monkeypatch.setenv("VAYESTA_MPI", "")
    assert vayesta._mpi_option() is None
    monkeypatch.setenv("VAYESTA_MPI", "0")
    assert vayesta._mpi_option() is False
    monkeypatch.setenv("VAYESTA_MPI", "1")
    assert vayesta._mpi_option() is True
    monkeypatch.setenv("VAYESTA_MPI", "yes")
    with pytest.raises(ValueError, match="VAYESTA_MPI"):
        vayesta._mpi_option()


@pytest.mark.parametrize(("option", "value"), [("--mpi", 1), ("--no-mpi", 0)])
def test_mpi_option_command_line(monkeypatch, option, value):
    # The deprecated command line options take precedence over the environment variable
    monkeypatch.setenv("VAYESTA_MPI", str(1 - value))
    monkeypatch.setattr(sys, "argv", ["prog", option])
    with pytest.warns(FutureWarning, match="VAYESTA_MPI=%d" % value):
        assert vayesta._mpi_option() is bool(value)


def test_mpi_option_with_invalid_output_option(monkeypatch):
    # An option for the output that cannot be parsed does not change whether MPI is used
    monkeypatch.delenv("VAYESTA_MPI", raising=False)
    monkeypatch.setattr(sys, "argv", ["prog", "--no-mpi", "--log-level", "debug"])
    with pytest.warns(FutureWarning, match="VAYESTA_MPI=0"):
        assert vayesta._mpi_option() is False


def test_mpi_option_invalid(monkeypatch):
    monkeypatch.setenv("VAYESTA_MPI", "0")
    monkeypatch.setattr(sys, "argv", ["prog", "--mpi=1"])
    with pytest.warns(FutureWarning, match="could not be parsed"):
        assert vayesta._mpi_option() is False


class FakeMPI:
    """Stands in for an enabled MPI interface."""

    log = None

    class world:
        @staticmethod
        def bcast(obj, root=0):
            return obj


def gdf_with_fake_mpi():
    df = pyscf.df.DF(testsystems.h2_dz.mol)
    df._cderi_to_save = "cderi.h5"
    return gdf_with_mpi(FakeMPI(), df)


@pytest.mark.parametrize(
    "create",
    [
        lambda: vayesta.ewf.EWF(testsystems.water_sto3g.rhf()),
        lambda: vayesta.rpa.RPA(testsystems.water_sto3g.rhf()),
        lambda: vayesta.rpa.ssRPA(testsystems.water_sto3g.rhf()),
        lambda: vayesta.rpa.ssRIRPA(testsystems.water_sto3g.rhf()),
        lambda: vayesta.core.foldscf.fold_scf(testsystems.h2_sto3g_k311.rhf()),
        lambda: vayesta.lattmod.Hubbard1D(6, hubbard_u=2.0),
        lambda: vayesta.lattmod.LatticeMF(testsystems.hubb_6_u0.mol),
        lambda: scf_with_mpi(FakeMPI(), pyscf.scf.RHF(testsystems.h2_dz.mol)),
        gdf_with_fake_mpi,
        lambda: make_cp_mol(testsystems.water_sto3g.mol, 0, rmax=0),
        lambda: CubeFile(testsystems.h2_sto3g_k311.mol),
    ],
    ids=[
        "EWF",
        "RPA",
        "ssRPA",
        "ssRIRPA",
        "fold_scf",
        "Hubbard1D",
        "LatticeMF",
        "mpi.scf",
        "mpi.gdf",
        "make_cp_mol",
        "CubeFile",
    ],
)
def test_entry_points_set_up_output(monkeypatch, create):
    calls = []
    monkeypatch.setattr(vayesta, "_ensure_setup", lambda: calls.append(None))
    create()
    assert calls


@pytest.mark.parametrize(
    ("create", "kwargs"),
    [(vayesta.ewf.EWF, {}), (vayesta.dmet.DMET, {}), (vayesta.edmet.EDMET, {"solver": "FCI"})],
    ids=["EWF", "DMET", "EDMET"],
)
def test_rohf_warning_in_output(tmp_path, not_setup, create, kwargs):
    """The warning of the factory functions is logged before the constructor of the embedding class is called."""
    create(testsystems.h3_sto3g.rohf(), **kwargs)
    for hdl in vayesta._handlers:
        hdl.flush()
    assert "Converting ROHF reference to UHF" in (tmp_path / "vlog.txt").read_text()
    assert "Converting ROHF reference to UHF" in (tmp_path / "verr.txt").read_text()
