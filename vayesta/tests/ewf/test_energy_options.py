import numpy as np
import pyscf.ao2mo
import pytest

import vayesta.ewf
from vayesta.tests import testsystems
from vayesta.tests.common import assert_allclose


@pytest.fixture(scope="module")
def emb_rhf_full_bath() -> vayesta.ewf.EWF:
    """Full-bath EWF-CCSD of water, with Lambda-amplitudes."""
    emb = vayesta.ewf.EWF(
        testsystems.water_631g.rhf(),
        bath_options=dict(bathtype="full"),
        solver_options=dict(solve_lambda=True, conv_tol=1e-10, conv_tol_normt=1e-8),
    )
    emb.kernel()
    return emb


def test_fragment_ccsd_t_energy_rhf() -> None:
    """Regression test: `calc_e_ccsd_t_corr=True` raised a TypeError in the fragment kernel."""
    emb = vayesta.ewf.EWF(
        testsystems.water_sto3g.rhf(),
        bath_options=dict(bathtype="full"),
        solver_options=dict(conv_tol=1e-10, conv_tol_normt=1e-8),
        calc_e_ccsd_t_corr=True,
    )
    emb.kernel()
    e_t = sum(x.symmetry_factor * x.results.e_corr_ccsd_t for x in emb.get_fragments(sym_parent=None))
    # With a full bath, the fragment contributions add up to the (T) correction of the full system:
    assert_allclose(e_t, testsystems.water_sto3g.rccsd().ccsd_t())
    assert_allclose(e_t, emb.get_ccsd_t_corr_energy())


def test_fragment_ccsd_t_energy_uhf() -> None:
    """Regression test: `calc_e_ccsd_t_corr=True` raised a TypeError in the fragment kernel (UHF)."""
    emb = vayesta.ewf.EWF(
        testsystems.water_cation_sto3g.uhf(),
        bath_options=dict(bathtype="full"),
        solver_options=dict(conv_tol=1e-10, conv_tol_normt=1e-8),
        calc_e_ccsd_t_corr=True,
    )
    emb.kernel()
    e_t = sum(x.symmetry_factor * x.results.e_corr_ccsd_t for x in emb.get_fragments(sym_parent=None))
    assert_allclose(e_t, testsystems.water_cation_sto3g.uccsd().ccsd_t())


def _rhf_ccsd_energy_t_as_lambda() -> float:
    """Total energy of the CCSD density matrices of water, with the T-amplitudes in place of the Lambda-amplitudes."""
    cc = testsystems.water_631g.rccsd()
    mf, mo = cc._scf, cc.mo_coeff
    dm1 = cc.make_rdm1(t1=cc.t1, t2=cc.t2, l1=cc.t1, l2=cc.t2)
    dm2 = cc.make_rdm2(t1=cc.t1, t2=cc.t2, l1=cc.t1, l2=cc.t2)
    nmo = mo.shape[-1]
    h1e = mo.T @ mf.get_hcore() @ mo
    eri = pyscf.ao2mo.restore(1, pyscf.ao2mo.kernel(mf.mol, mo), nmo)
    return np.einsum("pq,pq->", h1e, dm1) + np.einsum("pqrs,pqrs->", eri, dm2) / 2 + mf.energy_nuc()


def test_dm_t2only_energy(emb_rhf_full_bath: vayesta.ewf.EWF) -> None:
    """Regression test: the 1-DM part of functional='dm-t2only' used the Lambda- instead of the T-amplitudes."""
    emb = emb_rhf_full_bath
    e_ref = _rhf_ccsd_energy_t_as_lambda()
    assert_allclose(emb.e_mf + emb.get_e_corr(functional="dm-t2only"), e_ref)
    assert_allclose(emb.get_dm_energy(t_as_lambda=True), e_ref)
    # Without t_as_lambda, the Lambda-amplitudes are used in both parts:
    assert_allclose(emb.get_dm_energy(), testsystems.water_631g.rccsd().e_tot)
