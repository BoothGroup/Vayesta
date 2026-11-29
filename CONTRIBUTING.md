# Contributing to Vayesta

## Code

- New functions and methods need type hints for all parameters and the return value. Use the builtin generics and
  the union syntax (`list[int]`, `float | None`) and import `Callable`, `Iterator` etc. from `collections.abc`.
- Document functions with NumPy-style docstrings (`Parameters` / `Returns` sections), as in the existing code.
- In library code, raise an exception for failed runtime checks instead of using `assert`, which is skipped with
  `python -O`.
- Do not log a message before raising an exception with the same content.
- Format and lint with `ruff format` and `ruff check` (version pinned in `.pre-commit-config.yaml`; `pre-commit install`
  runs both on every commit) and type-check with `pyright` (`uv run pyright`). All three run in CI.

## Tests

- Tests live in `vayesta/tests` and run with `pytest`; CI runs `python .github/workflows/run_tests.py`.
- Write new tests as plain pytest functions, with `assert` statements. Put expensive setup that several tests share,
  such as an embedding calculation, into a fixture (e.g. with `scope="module"`).
- Compare arrays with `vayesta.tests.common.assert_allclose`. Its default tolerances cover the convergence thresholds
  of the solvers; pass `rtol` or `atol` only where a test needs different ones.
- Use the shared systems in `vayesta/tests/testsystems.py`.
- Bug fixes come with a regression test.
- Test classes derived from `vayesta.tests.common.TestCase` are legacy. Convert a test file to plain pytest only when
  changing it substantially anyway.
