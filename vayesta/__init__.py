import sys
import os
import argparse
import logging
import subprocess
import platform
import importlib
import warnings
from pathlib import Path
from types import ModuleType
from typing import Literal

from vayesta.core import cmdargs
from vayesta.mpi import init_mpi


__version__ = "1.0.1"


def _future_warning(message: str) -> None:
    """Emit a `FutureWarning` for the code that calls Vayesta.

    The warning is attributed to the first frame outside of the Vayesta package (e.g. to the line of the script which
    creates the embedding object), independent of the number of Vayesta frames in between.

    Parameters
    ----------
    message : str
        Message of the warning.
    """
    package = os.path.join(os.path.dirname(__file__), "")
    # As in warnings.warn, level 1 is this function and the frames of the import system are not counted. If all
    # frames are in Vayesta, the level is the one of the outermost frame.
    stacklevel = 0
    frame = sys._getframe()
    while frame is not None:
        filename = frame.f_code.co_filename
        if not ("importlib" in filename and "_bootstrap" in filename):
            stacklevel += 1
            if not filename.startswith(package):
                break
        frame = frame.f_back
    warnings.warn(message, FutureWarning, stacklevel=stacklevel)


def _mpi_option() -> bool | None:
    """Whether to use MPI, from the environment variable ``VAYESTA_MPI`` or the deprecated command line options.

    Returns
    -------
    use_mpi : bool or None
        True if mpi4py is required, False if it should not be imported, and None if it should be used if it can be
        imported.

    Raises
    ------
    ValueError
        If ``VAYESTA_MPI`` is set to a value other than 0 or 1.
    """
    # Parsed separately from the options for the output, which are reported when the output is set up
    try:
        option = cmdargs.parse_mpi_option()
    except argparse.ArgumentError as e:
        _future_warning(
            "Ignoring the command line options --mpi and --no-mpi, since they could not be parsed (%s). They are "
            "deprecated and will be removed in a future release; set the environment variable VAYESTA_MPI instead." % e
        )
        option = None
    if option is not None:
        _future_warning(
            "The command line options --mpi and --no-mpi are deprecated and will be removed in a future release. "
            "Set the environment variable VAYESTA_MPI=%d instead." % option
        )
        return option
    value = os.environ.get("VAYESTA_MPI", "")
    if value == "":
        return None
    if value not in ("0", "1"):
        raise ValueError("Environment variable VAYESTA_MPI must be 0 or 1, not %r" % value)
    return value == "1"


# Initialization of MPI
_use_mpi = _mpi_option()
if _use_mpi is None:
    init_mpi(True, required=False)
else:
    init_mpi(_use_mpi)
from vayesta.mpi import mpi

# Logging
from vayesta.core import vlog

vlog.init_logging()
log = vlog.getLogger(__name__)
# Avoids Python's last-resort handler printing to stderr if setup adds no handlers
log.addHandler(logging.NullHandler())

# --- Required and optional packages

import numpy
import scipy
import h5py
import pyscf


def import_optional(name: str) -> ModuleType | None:
    """Import an optional package, or return None if it is not installed."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


_required_packages: dict[str, ModuleType] = {"NumPy": numpy, "SciPy": scipy, "h5py": h5py, "PySCF": pyscf}
_optional_packages: dict[str, ModuleType | None] = {
    name: import_optional(name.lower()) for name in ("mpi4py", "cvxpy", "dyson", "ebcc", "pygnme")
}
dyson = _optional_packages["dyson"]
ebcc = _optional_packages["ebcc"]


def get_git_hash(path: str | os.PathLike[str]) -> str:
    """Short git hash of the repository at `path`, or "<Not Found>"."""
    cmd = ["git", f"--git-dir={Path(path) / '.git'}", "rev-parse", "--short", "HEAD"]
    try:
        return subprocess.check_output(cmd, universal_newlines=True, stderr=subprocess.STDOUT).rstrip()
    except (subprocess.CalledProcessError, OSError):
        # OSError: git is not installed
        return "<Not Found>"


def _system_info() -> str:
    def package_line(name: str, package: ModuleType | None) -> str:
        if package is None:
            return f"  * {name:<10}  not found"
        return f"  * {name:<10}  v{package.__version__:<8}  location: {Path(package.__file__ or '').parent}"

    lines = ["Required packages:"]
    lines += [package_line(name, package) for name, package in _required_packages.items()]
    lines += ["Optional packages:"]
    lines += [package_line(name, package) for name, package in _optional_packages.items()]
    lines += ["Git hashes:"]
    repos = {"Vayesta": Path(__file__).parent.parent}
    for name, package in (("PySCF", pyscf), ("Dyson", dyson), ("EBCC", ebcc)):
        repos[name] = Path(package.__file__ or "").parent.parent if package is not None else None
    for name, repo in repos.items():
        lines.append(f"  * {name + ':':<9} {get_git_hash(repo) if repo is not None else '<Not Found>'}")
    lines.append(f"System:  node= {platform.node()}  processor= {platform.processor()}")
    if mpi:
        lines.append(f"MPI:  rank= {mpi.rank}  size= {mpi.size}  node= {platform.node()}")
    lines.append("Environment variables:")
    lines.append(f"  OMP_NUM_THREADS= {os.getenv('OMP_NUM_THREADS')}")
    return "\n".join(lines)


def info() -> str:
    """Return the versions of Vayesta and its dependencies, and information about the system.

    Useful for bug reports: `print(vayesta.info())`.
    """
    return f"Vayesta version {__version__}\n{_system_info()}"


# --- Setup

# Handlers added by setup and new_log
_handlers: list[logging.Handler] = []
errhandler: logging.Handler | None = None
# True once setup has been called
_is_setup = False


def setup(
    log_level: int | None = None,
    logfile: str | Literal[False] | None = None,
    errfile: str | Literal[False] | None = None,
    errfile_level: int | None = None,
    quiet: bool | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    log_info: bool = True,
) -> None:
    """Set up the output of Vayesta, i.e. the handlers of the Vayesta logger.

    If this is not called, the default output is set up when the first embedding object (or another object of
    Vayesta that logs, e.g. of the RPA classes) is created. Calling it again replaces the handlers added by the
    previous call.

    Arguments that are None take their default value, as if they were not given. The command line is not used.

    Parameters
    ----------
    log_level : int, optional
        Log level of the Vayesta logger. Default: ``logging.INFO``.
    logfile : str or False, optional
        Name of the log file, or False for no log file. On MPI ranks other than the master rank, a log file is always
        written. Default: "vlog.txt".
    errfile : str or False, optional
        Name of the error log file, or False for no error log file. Default: "verr.txt".
    errfile_level : int, optional
        Log level of the error log file. Default: ``logging.WARNING``.
    quiet : bool, optional
        If True, do not log to stdout and stderr. Default: False.
    output_dir : str or os.PathLike, optional
        Directory of the log files. Default: current working directory.
    log_info : bool, optional
        If True, log the Vayesta version and, at debug level, the information returned by :func:`info`.
        Default: True.
    """
    global _is_setup
    _setup_handlers(
        log_level=logging.INFO if log_level is None else log_level,
        logfile="vlog.txt" if logfile is None else logfile,
        errfile="verr.txt" if errfile is None else errfile,
        errfile_level=logging.WARNING if errfile_level is None else errfile_level,
        quiet=False if quiet is None else quiet,
        output_dir="." if output_dir is None else output_dir,
    )
    _is_setup = True
    if log_info:
        log.info("Vayesta version %s", __version__)
        # Only collect the system information (which runs git) if it is logged
        if log.isEnabledFor(logging.DEBUG):
            log.debug("%s", _system_info())


def _ensure_setup() -> None:
    """Set up the default output, unless :func:`setup` has been called before.

    Called by the entry points of Vayesta, such as the constructor of the embedding classes. The default output uses
    the deprecated command line options, if any are given.
    """
    if _is_setup:
        return
    message = None
    try:
        options = cmdargs.parse_cmd_args()
    except argparse.ArgumentError as e:
        options = {}
        message = (
            "Ignoring Vayesta's command line options, since they could not be parsed (%s). The command line options "
            "are deprecated and will be removed in a future release; call vayesta.setup() to set up the output." % e
        )
    else:
        if options:
            kwargs = ", ".join("%s=%r" % item for item in options.items())
            message = (
                "Vayesta's command line options are deprecated and will be removed in a future release. "
                "Call vayesta.setup(%s) in the script instead." % kwargs
            )
    # Set up the output before warning, such that it is also set up if the warning is raised as an exception
    setup(**options)
    if message is not None:
        _future_warning(message)


def _setup_handlers(
    log_level: int,
    logfile: str | Literal[False],
    errfile: str | Literal[False],
    errfile_level: int,
    quiet: bool,
    output_dir: str | os.PathLike[str],
) -> None:
    global errhandler
    # Create the new handlers first, such that the previous configuration stays in place if this fails
    handlers: list[logging.Handler] = []
    new_errhandler = None
    add_handler = handlers.append
    fmt = vlog.VFormatter(indent=True)
    # Log to stream
    if not quiet and mpi.is_master:
        # Everything except logging.OUTPUT goes to stderr:
        errh = vlog.VStreamHandler(sys.stderr, formatter=fmt)
        errh.addFilter(vlog.LevelExcludeFilter(exclude=[logging.OUTPUT]))
        add_handler(errh)
        # Log level logging.OUTPUT to stdout
        outh = vlog.VStreamHandler(sys.stdout, formatter=fmt)
        outh.addFilter(vlog.LevelIncludeFilter(include=[logging.OUTPUT]))
        add_handler(outh)
    outdir = Path(output_dir) if output_dir else Path()
    if logfile or errfile or not mpi.is_master:
        outdir.mkdir(parents=True, exist_ok=True)
    # Log to file
    if logfile or not mpi.is_master:
        add_handler(vlog.VFileHandler(str(outdir / (logfile or "output")), formatter=fmt))
    # Error handler
    if errfile:
        errfmt = vlog.VFormatter(show_mpi_rank=True, indent=False)
        new_errhandler = vlog.VFileHandler(str(outdir / errfile), formatter=errfmt, add_mpi_rank=False)
        new_errhandler.setLevel(errfile_level)
        add_handler(new_errhandler)

    # Replace the handlers of the previous configuration
    for hdl in _handlers:
        log.removeHandler(hdl)
        hdl.close()
    _handlers[:] = handlers
    for hdl in handlers:
        log.addHandler(hdl)
    errhandler = new_errhandler
    log.setLevel(log_level)


def new_log(
    logname: str | os.PathLike[str], fmt: logging.Formatter | None = None, remove_existing: bool = True
) -> None:
    """Log to a new file `logname`.

    By default, this replaces the handlers added by Vayesta, except the error log file. Handlers added by other code
    are kept.
    """
    # Set up the default output first, such that it does not replace the new log file later
    _ensure_setup()
    if fmt is None:
        fmt = vlog.VFormatter(indent=True)
    if remove_existing:
        for hdl in _handlers[:]:
            if hdl is errhandler:
                continue
            log.removeHandler(hdl)
            hdl.close()
            _handlers.remove(hdl)
    hdl = vlog.VFileHandler(str(logname), formatter=fmt)
    log.addHandler(hdl)
    _handlers.append(hdl)
