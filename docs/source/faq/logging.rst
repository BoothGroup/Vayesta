.. include:: /include/links.rst

Controlling the output
----------------------

By default, Vayesta logs to the terminal and to the files ``vlog.txt`` and ``verr.txt`` (warnings and errors only).
This output is set up when the first embedding object (or another object of Vayesta that logs, e.g. of the RPA
classes or a lattice model) is created, not on ``import vayesta``.
It can be changed by calling ``vayesta.setup()`` in the job script:

.. code-block:: python

   import logging
   import vayesta

   vayesta.setup(log_level=logging.DEBUG, logfile="job.txt", errfile=False)

Arguments that are not given, or ``None``, keep their default values.
Calling ``vayesta.setup()`` again replaces the output set up by the previous call.
The extension ``.txt`` is added to log file names that do not end with it.
In MPI runs, the log file names get the suffix ``.mpi<rank>``, e.g. ``vlog.mpi0.txt``.

Vayesta's terminal output and log files can be switched off with

.. code-block:: python

   vayesta.setup(quiet=True, logfile=False, errfile=False, log_info=False)

Its messages are then only handled by the logging configuration of the program, via the logger ``"vayesta"``.
In MPI runs, the ranks other than the master rank still write a log file (``output.mpi<rank>.txt``).

To print the versions of Vayesta and its dependencies, e.g. for a bug report, use ``print(vayesta.info())``.

Command line options
^^^^^^^^^^^^^^^^^^^^

The command line options of the job script that set the output are deprecated and will be removed in a future
release (see `issue #220 <https://github.com/BoothGroup/Vayesta/issues/220>`_),
since they also take the options of programs that import Vayesta.
They are only used if ``vayesta.setup()`` is not called (otherwise they are ignored without a warning, since they
may be options of the program), and emit a ``FutureWarning`` with the equivalent call of ``vayesta.setup()``:

.. code-block:: console

   [~]$ python job.py --log job -vv            # vayesta.setup(logfile="job", log_level=10)
   [~]$ python job.py -q --errlog verr-job.txt  # vayesta.setup(quiet=True, errfile="verr-job.txt")

The other options are ``-o`` (``output_dir``), ``--log-level`` (``log_level``), ``--errlog-level``
(``errfile_level``), ``-v`` (``log_level=15``) and ``-vvv`` (``log_level=1``).
The options ``--mpi`` and ``--no-mpi`` are replaced by the environment variable ``VAYESTA_MPI`` (see :ref:`sec_mpi`).

.. note::

   Vayesta no longer removes these options from ``sys.argv``.
   A script that parses its own command line (e.g. with ``argparse``) and is still run with one of the options above
   now gets it as an unknown argument. Call ``vayesta.setup()`` in the script and remove the option from the
   command line.
