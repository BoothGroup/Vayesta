import pytest

from vayesta import dmet
from vayesta.tests import testsystems


def test_chempot_electron_number_within_tolerance() -> None:
    """Regression test: the chemical potential search stopped on a chemical potential change of
    max_elec_err * n(electrons), leaving electron number errors above that tolerance."""
    pytest.importorskip("cvxpy")
    mf = testsystems.h6_sto6g.rhf()
    emb = dmet.DMET(
        mf,
        solver="FCI",
        charge_consistent=False,
        bath_options=dict(bathtype="dmet"),
        oneshot=True,
        solver_options=dict(davidson_only=False, init_guess="mf"),
    )
    with emb.iao_fragmentation() as f:
        f.add_all_atomic_fragments()
    emb.kernel()
    # The fragments hold the results of the final chemical potential:
    nelec_hl = sum(x.get_nelectron_hl() for x in emb.get_fragments())
    assert abs(nelec_hl - mf.mol.nelectron) <= emb.opts.max_elec_err * mf.mol.nelectron
