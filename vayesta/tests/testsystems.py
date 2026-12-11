try:
    from functools import cache
except ImportError:
    from functools import lru_cache

    cache = lru_cache(maxsize=None)
import numpy as np
import copy

import pyscf

# Open boundary
import pyscf.gto
import pyscf.scf
import pyscf.mp
import pyscf.cc
import pyscf.fci
import pyscf.tools.ring

# Periodic boundary
import pyscf.pbc
import pyscf.pbc.gto
import pyscf.pbc.scf
import pyscf.pbc.cc
import pyscf.pbc.tools

from vayesta.lattmod import latt
from vayesta.misc import molecules
from vayesta.misc import solids


PYSCF_VERBOSITY = 0


class TestMolecule:
    """Molecular test system."""

    def __init__(self, atom, basis, auxbasis=None, verbose=PYSCF_VERBOSITY, **kwargs):
        super().__init__()
        mol = pyscf.gto.Mole()
        mol.atom = atom
        mol.basis = basis
        for key, val in kwargs.items():
            setattr(mol, key, val)
        mol.verbose = verbose
        mol.build()
        self.auxbasis = auxbasis
        self.mol = mol

    # --- Mean-field

    @cache
    def rhf(self):
        rhf = pyscf.scf.RHF(self.mol)
        if self.auxbasis is not None:
            if self.auxbasis is True:
                self.auxbasis = None
            rhf = rhf.density_fit(auxbasis=self.auxbasis)
        rhf.conv_tol = 1e-10
        rhf.conv_tol_grad = 1e-8
        rhf.kernel()
        assert rhf.converged
        return rhf

    @cache
    def uhf(self):
        uhf = pyscf.scf.UHF(self.mol)
        if self.auxbasis is not None:
            if self.auxbasis is True:
                self.auxbasis = None
            uhf = uhf.density_fit(auxbasis=self.auxbasis)
        uhf.conv_tol = 1e-10
        uhf.conv_tol_grad = 1e-8
        uhf.kernel()
        assert uhf.converged
        return uhf

    @cache
    def rohf(self):
        rohf = pyscf.scf.ROHF(self.mol)
        rohf.conv_tol = 1e-10
        rohf.conv_tol_grad = 1e-8
        rohf.kernel()
        assert rohf.converged
        return rohf

    @cache
    def uhf_stable(self):
        # Get uhf solution, and copy to avoid changing attributes.
        uhf = copy.copy(self.uhf())
        # Follow procedure from pyscf/examples/scf/32-break_spin_symm.py to ensure symmetry breaking in initial guess.
        # Use standard calculation as initial guess.
        dm0 = uhf.make_rdm1()
        uhf.kernel(dm0=(dm0[0], np.zeros_like(dm0[1])))

        # Repeat this procedure a few times; it should converge rapidly, but we don't want to get stuck in an
        # infinite loop if it doesn't.
        for i in range(5):
            # Check stability of current solution.
            try:
                int_c, ext_c, int_stab, ext_stab = uhf.stability(return_status=True)
            except pyscf.lib.exceptions.LinearDependencyError:
                # Degenerate systems can produce a zero trial vector in the stability solver.
                # In this case, keep the converged broken-symmetry solution.
                if uhf.converged:
                    return uhf
                raise
            # If we have a converged solution which is stable return.
            if int_stab and uhf.converged:
                return uhf
            # Run new calculation starting from result of stability analysis.
            uhf.kernel(dm0=uhf.make_rdm1(mo_coeff=int_c))
        else:
            # Don't want to get stuck in an infinite loop.
            raise RuntimeError("Could not obtain converged, stable UHF solution.")

    # --- MP2

    @cache
    def rmp2(self):
        rmp2 = pyscf.mp.MP2(self.rhf())
        rmp2.kernel()
        return rmp2

    @cache
    def ump2(self):
        ump2 = pyscf.mp.UMP2(self.uhf())
        ump2.kernel()
        return ump2

    # --- CCSD

    @cache
    def rccsd(self):
        rccsd = pyscf.cc.RCCSD(self.rhf())
        rccsd.conv_tol = 1e-10
        rccsd.conv_tol_normt = 1e-8
        rccsd.kernel()
        assert rccsd.converged
        rccsd.solve_lambda()
        assert rccsd.converged_lambda
        return rccsd

    @cache
    def uccsd(self):
        uccsd = pyscf.cc.UCCSD(self.uhf())
        uccsd.conv_tol = 1e-10
        uccsd.conv_tol_normt = 1e-8
        uccsd.kernel()
        assert uccsd.converged
        uccsd.solve_lambda()
        assert uccsd.converged_lambda
        return uccsd

    # --- FCI

    @cache
    def rfci(self):
        rfci = pyscf.fci.FCI(self.rhf())
        rfci.threads = 1
        rfci.conv_tol = 1e-12
        rfci.davidson_only = True
        rfci.kernel()
        return rfci

    @cache
    def ufci(self):
        ufci = pyscf.fci.FCI(self.uhf())
        ufci.threads = 1
        ufci.conv_tol = 1e-12
        ufci.davidson_only = True
        ufci.kernel()
        return ufci


class TestSolid:
    """Solid test system."""

    def __init__(
        self,
        a,
        atom,
        basis,
        kmesh=None,
        auxbasis=None,
        supercell=None,
        exxdiv="ewald",
        df="gdf",
        precision=1e-10,
        verbose=PYSCF_VERBOSITY,
        **kwargs,
    ):
        super().__init__()
        mol = pyscf.pbc.gto.Cell()
        mol.a = a
        mol.atom = atom
        mol.basis = basis
        if precision is not None:
            mol.precision = precision
        for key, val in kwargs.items():
            setattr(mol, key, val)
        mol.verbose = verbose
        mol.build()
        if supercell is not None:
            mol = pyscf.pbc.tools.super_cell(mol, supercell)
        self.supercell = supercell
        self.mol = mol
        self.kpts = self.mol.make_kpts(kmesh) if kmesh is not None else None
        self.df = df
        self.auxbasis = auxbasis
        self.exxdiv = exxdiv
        self._with_df = None
        self._hcore = None

    # --- Mean-field

    def _make_mf(self, mf_cls, kmf_cls):
        mf = mf_cls(self.mol) if self.kpts is None else kmf_cls(self.mol, self.kpts)
        # The DF integrals and the core Hamiltonian do not depend on spin and are shared between RHF and UHF
        if self.df == "gdf":
            mf = mf.density_fit(auxbasis=self.auxbasis, with_df=self._with_df)
        elif self.df == "rsgdf":
            mf = mf.rs_density_fit(auxbasis=self.auxbasis, with_df=self._with_df)
        self._with_df = getattr(mf, "with_df", None)
        self._cache_hcore(mf)
        mf.conv_tol = 1e-10
        mf.conv_tol_grad = 1e-8
        mf.exxdiv = self.exxdiv
        mf.kernel()
        assert mf.converged
        return mf

    def _cache_hcore(self, mf):
        """Cache the core Hamiltonian, which PySCF recomputes for every Fock matrix.

        This is expensive for low-dimensional systems, where the nuclear attraction is evaluated in reciprocal space.
        """
        get_hcore = mf.get_hcore
        mf_kpts = mf.kpt if self.kpts is None else mf.kpts

        def get_hcore_cached(cell=None, kpts=None, **kwargs):
            if (
                kwargs
                or (cell is not None and cell is not mf.cell)
                or (kpts is not None and not np.array_equal(kpts, mf_kpts))
            ):
                return get_hcore(cell, kpts, **kwargs)
            if self._hcore is None:
                self._hcore = get_hcore()
            return self._hcore.copy()

        mf.get_hcore = get_hcore_cached

    @cache
    def rhf(self):
        return self._make_mf(pyscf.pbc.scf.RHF, pyscf.pbc.scf.KRHF)

    @cache
    def uhf(self):
        return self._make_mf(pyscf.pbc.scf.UHF, pyscf.pbc.scf.KUHF)

    # --- MP2

    @cache
    def rmp2(self):
        mf = self.rhf()
        if self.kpts is None:
            rmp2 = pyscf.pbc.mp.RMP2(mf)
        else:
            rmp2 = pyscf.pbc.mp.KRMP2(mf)
        rmp2.kernel()
        return rmp2

    @cache
    def ump2(self):
        mf = self.uhf()
        if self.kpts is None:
            ump2 = pyscf.pbc.mp.UMP2(mf)
        else:
            ump2 = pyscf.pbc.mp.KUMP2(mf)
        ump2.kernel()
        return ump2

    # --- CCSD

    @cache
    def rccsd(self):
        mf = self.rhf()
        if self.kpts is None:
            rccsd = pyscf.pbc.cc.RCCSD(mf)
        else:
            rccsd = pyscf.pbc.cc.KRCCSD(mf)
        rccsd.conv_tol = 1e-10
        rccsd.conv_tol_normt = 1e-8
        rccsd.kernel()
        assert rccsd.converged
        if self.kpts is None:
            rccsd.solve_lambda()
            assert rccsd.converged_lambda
        return rccsd

    @cache
    def uccsd(self):
        mf = self.uhf()
        if self.kpts is None:
            uccsd = pyscf.pbc.cc.UCCSD(mf)
        else:
            uccsd = pyscf.pbc.cc.KUCCSD(mf)
        uccsd.conv_tol = 1e-10
        uccsd.conv_tol_normt = 1e-8
        uccsd.kernel()
        assert uccsd.converged
        if self.kpts is None:
            uccsd.solve_lambda()
            assert uccsd.converged_lambda
        return uccsd


class TestLattice:
    """Lattice test system."""

    def __init__(
        self,
        nsite,
        nelectron=None,
        spin=0,
        order=None,
        boundary="pbc",
        tiles=(1, 1),
        verbose=0,
        with_df=False,
        **kwargs,
    ):
        super().__init__()
        if isinstance(nsite, int):
            mol = latt.Hubbard1D(
                nsite,
                nelectron=nelectron,
                spin=spin,
                order=order,
                boundary=boundary,
            )
        else:
            mol = latt.Hubbard2D(
                nsite,
                nelectron=nelectron,
                spin=spin,
                order=order,
                tiles=tiles,
                boundary=boundary,
            )
        mol.verbose = verbose
        for key, val in kwargs.items():
            setattr(mol, key, val)
        self.mol = mol
        self.with_df = with_df

    # --- Mean-field

    @cache
    def rhf(self):
        rhf = latt.LatticeRHF(self.mol)
        if self.with_df:
            rhf = rhf.density_fit()
        rhf.conv_tol = 1e-12
        rhf.kernel()
        return rhf

    @cache
    def uhf(self):
        uhf = latt.LatticeUHF(self.mol)
        if self.with_df:
            uhf = uhf.density_fit()
        uhf.conv_tol = 1e-12
        uhf.kernel()
        return uhf


# --- Test Systems

# Molecules

h2_dz = TestMolecule("H 0 0 0; H 0 0 0.74", basis="cc-pvdz")
h2anion_dz = TestMolecule("H 0 0 0; H 0 0 0.74", basis="cc-pvdz", charge=-1, spin=1)
h2_sto3g_dissoc = TestMolecule("H 0 0 0; H 0 0 10.0", basis="sto3g")

h6_sto6g = TestMolecule(
    atom=["H %f %f %f" % xyz for xyz in pyscf.tools.ring.make(6, 1.0)],
    basis="sto6g",
)
h6_sto6g_df = TestMolecule(
    atom=["H %f %f %f" % xyz for xyz in pyscf.tools.ring.make(6, 1.0)],
    basis="sto6g",
    auxbasis="weigend",
)

water_sto3g = TestMolecule(atom=molecules.water(), basis="sto3g")
water_cation_sto3g = TestMolecule(atom=molecules.water(), basis="sto3g", charge=1, spin=1)

water_631g = TestMolecule(atom=molecules.water(), basis="6-31G", incore_anyway=True)
water_cation_631g = TestMolecule(atom=molecules.water(), basis="6-31G", charge=1, spin=1, incore_anyway=True)
water_631g_df = TestMolecule(atom=molecules.water(), basis="6-31G", auxbasis="6-31G")
water_cation_631g_df = TestMolecule(atom=molecules.water(), basis="6-31G", auxbasis="6-31G", charge=1, spin=1)

water_ccpvdz = TestMolecule(atom=molecules.water(), basis="cc-pvdz")
water_ccpvdz_df = TestMolecule(atom=molecules.water(), basis="cc-pvdz", auxbasis="cc-pvdz-jkfit")

ethanol_ccpvdz = TestMolecule(atom=molecules.ethanol(), basis="cc-pvdz")
ethanol_631g_df = TestMolecule(atom=molecules.ethanol(), basis="6-31G", auxbasis="6-31G")

lih_ccpvdz = TestMolecule(atom="Li 0 0 0; H 0 0 1.4", basis="cc-pvdz")
lih_631g = TestMolecule(atom="Li 0 0 0; H 0 0 1.4", basis="6-31g")

h2_ccpvdz = TestMolecule(atom="H1 0 0 0; H2 0 0 1.0", basis="cc-pvdz")
h2_ccpvdz_df = TestMolecule(atom="H1 0 0 0; H2 0 0 1.0", basis="cc-pvdz", auxbasis="cc-pvdz-jkfit")

h3_sto3g = TestMolecule(atom="H1 0 0 0; H2 0 0 1.0; H3 0 1.0 0", basis="sto3g", spin=1)
h3_ccpvdz = TestMolecule(atom="H1 0 0 0; H2 0 0 1.0; H3 0 1.0 0", basis="cc-pvdz", spin=1)
h3_ccpvdz_df = TestMolecule(atom="H1 0 0 0; H2 0 0 1.0; H3 0 1.0 0", basis="cc-pvdz", auxbasis="cc-pvdz-jkfit", spin=1)

h4_sto3g = TestMolecule(atom="H1 0 0 0; H2 0 0 1.0; H3 0 1.0 0; H4 0 1.0 1.0", basis="sto3g", spin=0)

heli_631g = TestMolecule(atom="He 0 0 0; Li 0 0 2.0", basis="6-31G", spin=1)
h6_dz = TestMolecule(atom=molecules.ring("H", 6, 1.0), basis="cc-pVDZ")

atoms = "N 0 0 -0.75; N 0 0 0.75"
n2_sto_150pm = TestMolecule(atoms, basis="cc-pvdz")
n2_sto_s4_150pm = TestMolecule(atoms, basis="cc-pvdz", spin=4)

n2_ccpvdz_df = TestMolecule("N1 0 0 0; N2 0 0 1.1", basis="cc-pvdz", auxbasis="cc-pvdz-jkfit")

f2_sto6g = TestMolecule(atom="F 0 0 0; F 0 0 1.2", basis="sto-6g")
f2_sto6g_df = TestMolecule(atom="F 0 0 0; F 0 0 1.2", basis="sto-6g", auxbasis=True)


# Solids

a = 2 * np.eye(3)
a[2, 2] = 4
nk = 3
opts = dict(basis="sto-3g", auxbasis="sto-3g", exp_to_discard=0.1)

h2_sto3g_k311 = TestSolid(a=a, atom="H 0 0 0 ; H 0 0 0.74", kmesh=(nk, 1, 1), **opts)
h2_sto3g_s311 = TestSolid(a=a, atom="H 0 0 0 ; H 0 0 0.74", supercell=(nk, 1, 1), **opts)

h3_sto3g_k311 = TestSolid(a=a, atom="H 0 0 0 ; H 0 0 1 ; H 0 0 2", kmesh=(nk, 1, 1), spin=3, **opts)
h3_sto3g_s311 = TestSolid(a=a, atom="H 0 0 0 ; H 0 0 1 ; H 0 0 2", supercell=(nk, 1, 1), spin=3, **opts)

a = a.copy()
a[2, 2] = 15.0
opts["dimension"] = 2
h2_sto3g_k31 = TestSolid(a=a, atom="H 0 0 0 ; H 0 0 0.74", kmesh=(nk, 1, 1), **opts)
h2_sto3g_s31 = TestSolid(a=a, atom="H 0 0 0 ; H 0 0 0.74", supercell=(nk, 1, 1), **opts)

h3_sto3g_k31 = TestSolid(a=a, atom="H 0 0 0 ; H 0 0 1 ; H 0 0 2", kmesh=(nk, 1, 1), spin=3, **opts)
h3_sto3g_s31 = TestSolid(a=a, atom="H 0 0 0 ; H 0 0 1 ; H 0 0 2", supercell=(nk, 1, 1), spin=3, **opts)

a, atom = solids.diamond()
opts = dict(basis="sto-3g", auxbasis="sto-3g", exp_to_discard=0.1)
mesh = (2, 1, 1)
diamond_sto3g_k211 = TestSolid(a=a, atom=atom, kmesh=mesh, **opts)
diamond_sto3g_s211 = TestSolid(a=a, atom=atom, supercell=mesh, **opts)

a, atom = solids.diamond()
opts = dict(basis="sto3g", auxbasis="sto3g", exp_to_discard=0.1)
mesh = (3, 3, 3)
diamond_sto3g_k333 = TestSolid(a=a, atom=atom, kmesh=mesh, **opts)
diamond_sto3g_s333 = TestSolid(a=a, atom=atom, supercell=mesh, **opts)

a = np.eye(3) * 3.0
a[2, 2] = 20.0
# TODO: precision lowered to 1e-15 due to bug in PySCF v2.1
# Use precision 1e-8 again once this is fixed
he_k32 = TestSolid(
    a, atom="He 0 0 0", dimension=2, basis="def2-svp", auxbasis="def2-svp-ri", precision=1e-15, kmesh=(3, 2, 1)
)
he_s32 = TestSolid(
    a, atom="He 0 0 0", dimension=2, basis="def2-svp", auxbasis="def2-svp-ri", precision=1e-15, supercell=(3, 2, 1)
)

a = np.eye(3) * 3.0
a[1, 1] = a[2, 2] = 30.0
he_k3 = TestSolid(
    a,
    atom="He 0 0 0",
    dimension=1,
    low_dim_ft_type="inf_vacuum",
    basis="def2-svp",
    auxbasis="def2-svp-ri",
    kmesh=(3, 1, 1),
)
he_s3 = TestSolid(
    a,
    atom="He 0 0 0",
    dimension=1,
    low_dim_ft_type="inf_vacuum",
    basis="def2-svp",
    auxbasis="def2-svp-ri",
    supercell=(3, 1, 1),
)

a = np.eye(3) * 5
opts = dict(basis="631g", auxbasis="def2-svp-ri", mesh=[11, 11, 11])
he2_631g_k222 = TestSolid(a=a, atom="He 3 2 3; He 1 1 1", kmesh=(2, 2, 2), **opts)
he2_631g_s222 = TestSolid(a=a, atom="He 3 2 3; He 1 1 1", supercell=(2, 2, 2), **opts)

a, atom = solids.rocksalt(atoms=["Li", "H"])
lih_k221 = TestSolid(a=a, atom=atom, basis="def2-svp", auxbasis="def2-svp-ri", kmesh=(2, 1, 1), exp_to_discard=0.1)
lih_s221 = TestSolid(a=a, atom=atom, basis="def2-svp", auxbasis="def2-svp-ri", supercell=(2, 1, 1), exp_to_discard=0.1)

a = np.eye(3) * 3.0
he_k321 = TestSolid(a, atom="He 0 0 0", basis="def2-svp", auxbasis="def2-svp-ri", kmesh=(3, 2, 1))
he_s321 = TestSolid(a, atom="He 0 0 0", basis="def2-svp", auxbasis="def2-svp-ri", supercell=(3, 2, 1))

a, atom = solids.graphene()
opts = dict(basis="sto3g", auxbasis="sto3g", exp_to_discard=0.1, dimension=2)
mesh = (2, 1, 1)
graphene_sto3g_k211 = TestSolid(a=a, atom=atom, kmesh=mesh, **opts)
graphene_sto3g_s211 = TestSolid(a=a, atom=atom, supercell=mesh, **opts)


# Lattices

hubb_6_u0 = TestLattice(6, hubbard_u=0.0, nelectron=6)
hubb_10_u2 = TestLattice(10, hubbard_u=2.0, nelectron=10)
hubb_10_u4 = TestLattice(10, hubbard_u=4.0, nelectron=16, boundary="apbc")
hubb_14_u4 = TestLattice(14, hubbard_u=4.0, nelectron=14, boundary="pbc")
hubb_14_u4_df = TestLattice(14, hubbard_u=4.0, nelectron=14, boundary="pbc", with_df=True)

hubb_6x6_u0_1x1imp = TestLattice((6, 6), hubbard_u=0.0, nelectron=26, tiles=(1, 1), boundary="pbc")
hubb_6x6_u2_1x1imp = TestLattice((6, 6), hubbard_u=2.0, nelectron=26, tiles=(1, 1), boundary="pbc")
hubb_6x6_u6_1x1imp = TestLattice((6, 6), hubbard_u=6.0, nelectron=26, tiles=(1, 1), boundary="pbc")
hubb_8x8_u2_2x2imp = TestLattice((8, 8), hubbard_u=2.0, nelectron=50, tiles=(2, 2), boundary="pbc")
hubb_8x8_u2_2x1imp = TestLattice((8, 8), hubbard_u=2.0, nelectron=50, tiles=(2, 1), boundary="pbc")
