"""Deprecated command line options of Vayesta.

The options are read from `sys.argv`, which also contains the options of programs that import Vayesta. They will be
removed; use :func:`vayesta.setup` and the environment variable ``VAYESTA_MPI`` instead.
"""

import argparse
import sys
from collections.abc import Sequence
from typing import Any


def _make_parser() -> argparse.ArgumentParser:
    """Create a parser for a part of Vayesta's options, to which the options are added by the caller.

    Returns
    -------
    parser : argparse.ArgumentParser
        Parser that does not add options that are not given to the namespace and raises an `argparse.ArgumentError`
        instead of exiting. It has no ``--help`` option, since this would exit the program that imports Vayesta.
    """
    return argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS, exit_on_error=False
    )


def _get_argv(argv: Sequence[str] | None) -> list[str]:
    """Return the arguments to parse: `argv`, or the command line arguments if it is None."""
    return sys.argv[1:] if argv is None else list(argv)


def parse_cmd_args(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Return the Vayesta options for the output given on the command line.

    Other arguments are ignored, and `sys.argv` is not modified. The options ``--mpi`` and ``--no-mpi`` are parsed
    by :func:`parse_mpi_option`.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments to parse. Default: ``sys.argv[1:]``.

    Returns
    -------
    options : dict
        The options that were given. The keys are the keyword arguments of :func:`vayesta.setup`.

    Raises
    ------
    argparse.ArgumentError
        If the value of an option is missing or invalid.
    """
    parser = _make_parser()
    # The destinations are the keyword arguments of vayesta.setup()
    parser.add_argument("-o", "--output-dir", dest="output_dir")
    parser.add_argument("--log", dest="logfile")
    parser.add_argument("--errlog", dest="errfile")
    parser.add_argument("--log-level", dest="log_level", type=int)
    parser.add_argument("--errlog-level", dest="errfile_level", type=int)
    parser.add_argument("-q", "--quiet", dest="quiet", action="store_true")
    parser.add_argument("-v", dest="log_level", action="store_const", const=15)
    parser.add_argument("-vv", dest="log_level", action="store_const", const=10)
    parser.add_argument("-vvv", dest="log_level", action="store_const", const=1)
    args, _ = parser.parse_known_args(_get_argv(argv))
    return vars(args)


def parse_mpi_option(argv: Sequence[str] | None = None) -> bool | None:
    """Return the value of the options ``--mpi`` and ``--no-mpi`` given on the command line.

    These are parsed separately from the options for the output, such that an invalid value of one of those does
    not change whether MPI is used.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments to parse. Default: ``sys.argv[1:]``.

    Returns
    -------
    mpi : bool or None
        True for ``--mpi``, False for ``--no-mpi`` and None if neither is given.

    Raises
    ------
    argparse.ArgumentError
        If one of the options is given with a value, e.g. ``--mpi=1``.
    """
    parser = _make_parser()
    parser.add_argument("--mpi", dest="mpi", action="store_true")
    parser.add_argument("--no-mpi", dest="mpi", action="store_false")
    args, _ = parser.parse_known_args(_get_argv(argv))
    return getattr(args, "mpi", None)
