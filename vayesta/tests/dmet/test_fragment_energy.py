import pytest

from vayesta import dmet
from vayesta.tests import testsystems
from vayesta.tests.common import assert_allclose


def test_fragment_energy_uses_cached_fock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: the DMET fragment energy rebuilt the Fock matrix (J and K) via `mf.get_fock()`."""
    pytest.importorskip("cvxpy")
    emb = dmet.DMET(
        testsystems.h6_sto6g.rhf(),
        solver="FCI",
        charge_consistent=True,
        bath_options=dict(bathtype="dmet"),
        conv_tol=1e-9,
        max_elec_err=1e-8,
        solver_options=dict(davidson_only=False, init_guess="mf"),
    )
    with emb.iao_fragmentation() as f:
        f.add_atomic_fragment([0, 1])
        f.add_atomic_fragment([2, 3])
        f.add_atomic_fragment([4, 5])

    def get_fock(*args, **kwargs):
        raise AssertionError("mf.get_fock() called during the DMET calculation")

    monkeypatch.setattr(emb.mf, "get_fock", get_fock)
    emb.kernel()
    monkeypatch.undo()
    assert emb.converged
    # Energy converged in the electron number (max_elec_err=1e-8), as in tests/dmet/test_molecule.py::test_cc:
    assert_allclose(emb.e_tot, -3.2591609682)
    # The cached Fock matrix follows the updates of the mean-field during the self-consistency:
    assert_allclose(emb.get_fock(), emb.mf.get_fock())
