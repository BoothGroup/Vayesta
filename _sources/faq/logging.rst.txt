.. include:: /include/links.rst

Controlling the output
----------------------

On import, Vayesta logs to the terminal and to the files ``vlog.txt`` and ``verr.txt`` (warnings and errors only).
This can be changed by calling ``vayesta.setup()`` in the job script:

.. code-block:: python

   import logging
   import vayesta

   vayesta.setup(log_level=logging.DEBUG, logfile="job.txt", errfile=False)

Arguments that are not given keep their default values (or the values of the command line options below).
Calling ``vayesta.setup()`` again replaces the output set up by the previous call.
The extension ``.txt`` is added to log file names that do not end with it.
In MPI runs, the log file names get the suffix ``.mpi<rank>``, e.g. ``vlog.mpi0.txt``.

Vayesta's terminal output and log files can be switched off with

.. code-block:: python

   vayesta.setup(quiet=True, logfile=False, errfile=False, log_info=False)

Its messages are then only handled by the logging configuration of the program, via the logger ``"vayesta"``.
In MPI runs, the ranks other than the master rank still write a log file (``output.mpi<rank>.txt``).
Note that this only applies after the call: ``import vayesta`` currently still sets up the default output first.

To print the versions of Vayesta and its dependencies, e.g. for a bug report, use ``print(vayesta.info())``.

Command line options
^^^^^^^^^^^^^^^^^^^^

The output can also be set with command line options of the job script.
These options are planned to be removed (see `issue #220 <https://github.com/BoothGroup/Vayesta/issues/220>`_),
since they also take the options of programs that import Vayesta. New scripts should call ``vayesta.setup()``
instead.

.. code-block:: console

   [~]$ python job.py --log job -vv            # Log file job.txt, debug level
   [~]$ python job.py -q --errlog verr-job.txt  # No terminal output, different error log

Run ``python -c "import vayesta" --help`` for all options.
