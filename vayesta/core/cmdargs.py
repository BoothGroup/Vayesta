"""Deprecated command line options of Vayesta.

The options are read from `sys.argv`, which also contains the options of programs that import Vayesta. They will be
removed; use :func:`vayesta.setup` and the environment variable ``VAYESTA_MPI`` instead.
"""

import argparse
import sys
from collections.abc import Sequence
from typing import Any


def _make_parser() -> argparse.ArgumentParser:
    # Options that are not given are not added to the namespace (argument_default=SUPPRESS). There is no --help
    # option, since it would exit the program that imports Vayesta.
    parser = argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS, exit_on_error=False
    )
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
    # MPI
    parser.add_argument("--mpi", dest="mpi", action="store_true")
    parser.add_argument("--no-mpi", dest="mpi", action="store_false")
    return parser


def parse_cmd_args(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Return the Vayesta options given on the command line.

    Other arguments are ignored, and `sys.argv` is not modified.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments to parse. Default: ``sys.argv[1:]``.

    Returns
    -------
    options : dict
        The options that were given. The keys are the keyword arguments of :func:`vayesta.setup`, and ``"mpi"``
        for the options ``--mpi`` (True) and ``--no-mpi`` (False).

    Raises
    ------
    argparse.ArgumentError
        If the value of an option is missing or invalid.
    """
    if argv is None:
        argv = sys.argv[1:]
    args, _ = _make_parser().parse_known_args(list(argv))
    return vars(args)
