import numbers
import numpy as np
from vayesta.core.util import AbstractMethodError, brange, dot, einsum, fix_orbital_sign, hstack, time_string, timer
from vayesta.core import spinalg
from vayesta.core.types import Cluster
from vayesta.core.bath import helper
from vayesta.core.bath.bath import Bath


class BNO_Threshold:
    def __init__(self, type, threshold):
        """
        number:             Fixed number of BNOs
        occupation:         Occupation threshold for BNOs ("eta")
        truncation:         Maximum number of electrons to be ignored
        electron-percent:   Add BNOs until 100-x% of the total number of all electrons is captured
        excited-percent:    Add BNOs until 100-x% of the total number of excited electrons is captured
        """
        if type not in ("number", "occupation", "truncation", "electron-percent", "excited-percent"):
            raise ValueError()
        self.type = type
        self.threshold = threshold

    def __repr__(self):
        return "%s(type=%s, threshold=%g)" % (self.__class__.__name__, self.type, self.threshold)

    def get_number(self, bno_occup, electron_total=None):
        """Get number of BNOs."""
        nbno = len(bno_occup)
        if nbno == 0:
            return 0
        if self.type == "number":
            return self.threshold
        if self.type in ("truncation", "electron-percent", "excited-percent"):
            npos = np.clip(bno_occup, 0.0, None)
            nexcited = np.sum(npos)
            nelec0 = 0
            if self.type == "truncation":
                ntarget = nexcited - self.threshold
            elif self.type == "electron-percent":
                assert electron_total is not None
                ntarget = (1.0 - self.threshold) * electron_total
                nelec0 = electron_total - nexcited
            elif self.type == "excited-percent":
                ntarget = (1.0 - self.threshold) * nexcited
            for bno_number in range(nbno + 1):
                nelec = nelec0 + np.sum(npos[:bno_number])
                if nelec >= ntarget:
                    return bno_number
            raise RuntimeError()
        if self.type == "occupation":
            return np.count_nonzero(bno_occup >= self.threshold)
        raise RuntimeError()


class BNO_Bath(Bath):
    """Bath natural orbital (BNO) bath, requires DMET bath."""

    def __init__(self, fragment, dmet_bath, occtype, *args, c_buffer=None, canonicalize=True, **kwargs):
        super().__init__(fragment, *args, **kwargs)
        self.dmet_bath = dmet_bath
        if occtype not in ("occupied", "virtual"):
            raise ValueError("Invalid occtype: %s" % occtype)
        self.occtype = occtype
        self.c_buffer = c_buffer
        # Canonicalization can be set separately for occupied and virtual:
        if np.ndim(canonicalize) == 0:
            canonicalize = (canonicalize, canonicalize)
        self.canonicalize = canonicalize
        # Coefficients, occupations, and correlation energy:
        self.coeff, self.occup, self.ecorr = self.kernel()

    @property
    def c_cluster_occ(self):
        """Occupied DMET cluster orbitals."""
        return self.dmet_bath.c_cluster_occ

    @property
    def c_cluster_vir(self):
        """Virtual DMET cluster orbitals."""
        return self.dmet_bath.c_cluster_vir

    def make_bno_coeff(self, *args, **kwargs):
        raise AbstractMethodError()

    @property
    def c_env(self):
        if self.occtype == "occupied":
            return self.dmet_bath.c_env_occ
        if self.occtype == "virtual":
            return self.dmet_bath.c_env_vir

    @property
    def ncluster(self):
        if self.occtype == "occupied":
            return self.dmet_bath.c_cluster_occ.shape[-1]
        if self.occtype == "virtual":
            return self.dmet_bath.c_cluster_vir.shape[-1]

    def kernel(self):
        c_env = self.c_env
        if self.spin_restricted and (c_env.shape[-1] == 0):
            return c_env, np.zeros(0), None
        if self.spin_unrestricted and (c_env[0].shape[-1] + c_env[1].shape[-1] == 0):
            return c_env, tuple(2 * [np.zeros(0)]), None
        self.log.info("Making %s BNOs", self.occtype.capitalize())
        self.log.info("-------%s-----", len(self.occtype) * "-")
        self.log.changeIndentLevel(1)
        coeff, occup, ecorr = self.make_bno_coeff()
        self.log_histogram(occup)
        self.log.changeIndentLevel(-1)
        self.coeff = coeff
        self.occup = occup
        return coeff, occup, ecorr

    def log_histogram(self, n_bno):
        if len(n_bno) == 0:
            return
        self.log.info("%s BNO histogram:", self.occtype.capitalize())
        bins = np.hstack([-np.inf, np.logspace(-3, -10, 8)[::-1], np.inf])
        labels = "    " + "".join("{:{w}}".format("E-%d" % d, w=5) for d in range(3, 11))
        self.log.info(helper.make_histogram(n_bno, bins=bins, labels=labels))

    def get_bath(self, bno_threshold=None, **kwargs):
        return self.truncate_bno(self.coeff, self.occup, bno_threshold=bno_threshold, **kwargs)

    @staticmethod
    def _has_frozen(c_frozen):
        return c_frozen.shape[-1] > 0

    def get_finite_bath_correction(self, c_active, c_frozen):
        if not self._has_frozen(c_frozen):
            return 0
        e1 = self.ecorr
        actspace = self.get_active_space(c_active=c_active)
        # --- Canonicalization
        fock = self.base.get_fock_for_bath()
        if self.canonicalize[0]:
            self.log.debugv("Canonicalizing occupied orbitals")
            c_active_occ = self.fragment.canonicalize_mo(actspace.c_active_occ, fock=fock)[0]
        else:
            c_active_occ = actspace.c_active_occ
        if self.canonicalize[1]:
            self.log.debugv("Canonicalizing virtual orbitals")
            c_active_vir = self.fragment.canonicalize_mo(actspace.c_active_vir, fock=fock)[0]
        else:
            c_active_vir = actspace.c_active_vir
        actspace = Cluster.from_coeffs(c_active_occ, c_active_vir, actspace.c_frozen_occ, actspace.c_frozen_vir)
        e0 = self._make_t2(actspace, fock, energy_only=True)[1]
        e_fbc = e1 - e0
        return e_fbc

    def truncate_bno(self, coeff, occup, bno_threshold=None, verbose=True):
        """Split natural orbitals (NO) into bath and rest."""

        header = "%s BNOs:" % self.occtype

        if isinstance(bno_threshold, numbers.Number):
            bno_threshold = BNO_Threshold("occupation", bno_threshold)
        nelec_cluster = self.dmet_bath.get_cluster_electrons()
        bno_number = bno_threshold.get_number(occup, electron_total=nelec_cluster)

        # Logging
        if verbose:
            if header:
                self.log.info(header.capitalize())
            fmt = "  %4s: N= %4d  max= % 9.3g  min= % 9.3g  sum= % 9.3g ( %7.3f %%)"

            def log_space(name, n_part):
                if len(n_part) == 0:
                    self.log.info(fmt[: fmt.index("max")].rstrip(), name, 0)
                    return
                with np.errstate(invalid="ignore"):  # supress 0/0 warning
                    self.log.info(
                        fmt,
                        name,
                        len(n_part),
                        max(n_part),
                        min(n_part),
                        np.sum(n_part),
                        100 * np.sum(n_part) / np.sum(occup),
                    )

            log_space("Bath", occup[:bno_number])
            log_space("Rest", occup[bno_number:])

        c_bath, c_rest = np.hsplit(coeff, [bno_number])
        return c_bath, c_rest

    def get_active_space(self, c_active=None):
        dmet_bath = self.dmet_bath
        nao = self.mol.nao
        empty = np.zeros((nao, 0)) if self.spin_restricted else np.zeros((2, nao, 0))
        if self.occtype == "occupied":
            if c_active is None:
                c_active_occ = spinalg.hstack_matrices(dmet_bath.c_cluster_occ, self.c_env)
            else:
                c_active_occ = c_active
            c_frozen_occ = empty
            if self.c_buffer is not None:
                raise NotImplementedError
            c_active_vir = dmet_bath.c_cluster_vir
            c_frozen_vir = dmet_bath.c_env_vir
        elif self.occtype == "virtual":
            if c_active is None:
                c_active_vir = spinalg.hstack_matrices(dmet_bath.c_cluster_vir, self.c_env)
            else:
                c_active_vir = c_active
            c_frozen_vir = empty
            if self.c_buffer is None:
                c_active_occ = dmet_bath.c_cluster_occ
                c_frozen_occ = dmet_bath.c_env_occ
            else:
                c_active_occ = spinalg.hstack_matrices(dmet_bath.c_cluster_occ, self.c_buffer)
                ovlp = self.fragment.base.get_ovlp()
                r = dot(self.c_buffer.T, ovlp, dmet_bath.c_env_occ)
                dm_frozen = np.eye(dmet_bath.c_env_occ.shape[-1]) - np.dot(r.T, r)
                e, r = np.linalg.eigh(dm_frozen)
                c_frozen_occ = np.dot(dmet_bath.c_env_occ, r[:, e > 0.5])

        actspace = Cluster.from_coeffs(c_active_occ, c_active_vir, c_frozen_occ, c_frozen_vir)
        return actspace

    def _rotate_dm(self, dm, rot):
        return dot(rot, dm, rot.T)

    def _dm_take_env(self, dm):
        ncluster = self.ncluster
        self.log.debugv("n(cluster)= %d", ncluster)
        self.log.debugv("tr(D)= %g", np.trace(dm))
        dm = dm[ncluster:, ncluster:]
        self.log.debugv("tr(D[env,env])= %g", np.trace(dm))
        return dm

    def _diagonalize_dm(self, dm):
        n_bno, r_bno = np.linalg.eigh(dm)
        sort = np.s_[::-1]
        n_bno = n_bno[sort]
        r_bno = r_bno[:, sort]
        return r_bno, n_bno


class BNO_Bath_UHF(BNO_Bath):
    def _rotate_dm(self, dm, rot):
        return (super()._rotate_dm(dm[0], rot[0]), super()._rotate_dm(dm[1], rot[1]))

    @property
    def ncluster(self):
        if self.occtype == "occupied":
            return (self.dmet_bath.c_cluster_occ[0].shape[-1], self.dmet_bath.c_cluster_occ[1].shape[-1])
        if self.occtype == "virtual":
            return (self.dmet_bath.c_cluster_vir[0].shape[-1], self.dmet_bath.c_cluster_vir[1].shape[-1])

    def _dm_take_env(self, dm):
        ncluster = self.ncluster
        self.log.debugv("n(cluster)= (%d, %d)", ncluster[0], ncluster[1])
        self.log.debugv("tr(alpha-D)= %g", np.trace(dm[0]))
        self.log.debugv("tr( beta-D)= %g", np.trace(dm[1]))
        dm = (dm[0][ncluster[0] :, ncluster[0] :], dm[1][ncluster[1] :, ncluster[1] :])
        self.log.debugv("tr(alpha-D[env,env])= %g", np.trace(dm[0]))
        self.log.debugv("tr( beta-D[env,env])= %g", np.trace(dm[1]))
        return dm

    def _diagonalize_dm(self, dm):
        r_bno_a, n_bno_a = super()._diagonalize_dm(dm[0])
        r_bno_b, n_bno_b = super()._diagonalize_dm(dm[1])
        return (r_bno_a, r_bno_b), (n_bno_a, n_bno_b)

    def log_histogram(self, n_bno):
        if len(n_bno[0]) == len(n_bno[0]) == 0:
            return
        self.log.info("%s BNO histogram (alpha/beta):", self.occtype.capitalize())
        bins = np.hstack([-np.inf, np.logspace(-3, -10, 8)[::-1], np.inf])
        labels = "    " + "".join("{:{w}}".format("E-%d" % d, w=5) for d in range(3, 11))
        ha = helper.make_histogram(n_bno[0], bins=bins, labels=labels, rstrip=False).split("\n")
        hb = helper.make_histogram(n_bno[1], bins=bins, labels=labels).split("\n")
        for i in range(len(ha)):
            self.log.info(ha[i] + "   " + hb[i])

    def truncate_bno(self, coeff, occup, *args, **kwargs):
        c_bath_a, c_rest_a = super().truncate_bno(coeff[0], occup[0], *args, **kwargs)
        c_bath_b, c_rest_b = super().truncate_bno(coeff[1], occup[1], *args, **kwargs)
        return (c_bath_a, c_bath_b), (c_rest_a, c_rest_b)

    @staticmethod
    def _has_frozen(c_frozen):
        return (c_frozen[0].shape[-1] + c_frozen[1].shape[-1]) > 0


class MP2_BNO_Bath(BNO_Bath):
    def __init__(self, *args, project_dmet_order=0, project_dmet_mode="full", project_dmet=None, **kwargs):
        # Backwards compatibility:
        if project_dmet:
            project_dmet_order = 1
            project_dmet_mode = project_dmet
        self.project_dmet_order = project_dmet_order
        self.project_dmet_mode = project_dmet_mode
        super().__init__(*args, **kwargs)
        if project_dmet:
            # Log isn't set at the top of the function
            self.log.warning("project_dmet is deprecated; use project_dmet_order and project_dmet_mode.")

    def _make_t2(self, actspace, fock, eris=None, max_memory=None, blksize=None, energy_only=False):
        """Make T2 amplitudes and pair correlation energies."""

        if eris is None:
            eris, cderi, cderi_neg = self.get_eris_or_cderi(actspace)
        # (ov|ov)
        if eris is not None:
            self.log.debugv("Making T2 amplitudes from ERIs")
            assert eris.ndim == 4
            nocc, nvir = eris.shape[:2]
        # (L|ov)
        elif cderi is not None:
            self.log.debugv("Making T2 amplitudes from CD-ERIs")
            assert cderi.ndim == 3
            assert cderi_neg is None or cderi_neg.ndim == 3
            nocc, nvir = cderi.shape[1:]
        else:
            raise ValueError()

        # Fragment projector:
        ovlp = self.base.get_ovlp()
        rfrag = dot(actspace.c_active_occ.T, ovlp, self.c_frag)

        t2 = np.empty((nocc, nocc, nvir, nvir)) if not energy_only else None
        mo_energy = self._get_mo_energy(fock, actspace)
        eia = mo_energy[:nocc, None] - mo_energy[None, nocc:]
        max_memory = max_memory or int(1e9)
        if blksize is None:
            blksize = int(max_memory / max(nocc * nvir * nvir * 8, 1))
        nenv = nocc if self.occtype == "occupied" else nvir
        ecorr = 0
        for blk in brange(0, nocc, blksize):
            if eris is not None:
                gijab = eris[blk].transpose(0, 2, 1, 3)
            else:
                gijab = einsum("Lia,Ljb->ijab", cderi[:, blk], cderi)
                if cderi_neg is not None:
                    gijab -= einsum("Lia,Ljb->ijab", cderi_neg[:, blk], cderi_neg)
            eijab = eia[blk][:, None, :, None] + eia[None, :, None, :]
            t2blk = gijab / eijab
            if not energy_only:
                t2[blk] = t2blk
            # Projected correlation energy:
            tp = einsum("ix,i...->x...", rfrag[blk], t2blk)
            gp = einsum("ix,i...->x...", rfrag[blk], gijab)
            ecorr += 2 * einsum("ijab,ijab->", tp, gp) - einsum("ijab,ijba->", tp, gp)

        return t2, ecorr

    def _get_mo_energy(self, fock, actspace):
        c_act = actspace.c_active
        mo_energy = einsum("ai,ab,bi->i", c_act, fock, c_act)
        return mo_energy

    def _get_eris(self, actspace):
        # We only need the (ov|ov) block for MP2:
        mo_coeff = 2 * [actspace.c_active_occ, actspace.c_active_vir]
        eris = self.base.get_eris_array(mo_coeff)
        return eris

    def _get_cderi(self, actspace):
        # We only need the (L|ov) block for MP2:
        mo_coeff = (actspace.c_active_occ, actspace.c_active_vir)
        cderi, cderi_neg = self.base.get_cderi(mo_coeff)
        return cderi, cderi_neg

    def get_eris_or_cderi(self, actspace):
        eris = cderi = cderi_neg = None
        t0 = timer()
        if self.fragment.base.has_df:
            cderi, cderi_neg = self._get_cderi(actspace)
        else:
            eris = self._get_eris(actspace)
        self.log.timingv("Time for AO->MO transformation: %s", time_string(timer() - t0))
        # TODO: Reuse previously obtained integral transformation into N^2 sized quantity (rather than N^4)
        # else:
        #    self.log.debug("Transforming previous eris.")
        #    eris = transform_mp2_eris(eris, actspace.c_active_occ, actspace.c_active_vir, ovlp=self.base.get_ovlp())
        return eris, cderi, cderi_neg

    def _get_dmet_projector_weights(self, eig):
        assert np.all(eig > -1e-10)
        assert np.all(eig - 1 < 1e-10)
        eig = np.clip(eig, 0, 1)
        mode = self.project_dmet_mode
        if mode == "full":
            weights = np.zeros(len(eig))
        elif mode == "half":
            weights = np.full(len(eig), 0.5)
        elif mode == "linear":
            weights = 2 * abs(np.fmin(eig, 1 - eig))
        elif mode == "cosine":
            weights = (1 - np.cos(2 * eig * np.pi)) / 2
        elif mode == "cosine-half":
            weights = (1 - np.cos(2 * eig * np.pi)) / 4
        elif mode == "entropy":
            weights = 4 * eig * (1 - eig)
        elif mode == "sqrt-entropy":
            weights = 2 * np.sqrt(eig * (1 - eig))
        elif mode == "squared-entropy":
            weights = (4 * eig * (1 - eig)) ** 2
        else:
            raise ValueError("Invalid value for project_dmet_mode: %s" % mode)
        assert np.all(weights > -1e-14)
        assert np.all(weights - 1 < 1e-14)
        weights = np.clip(weights, 0, 1)
        return weights

    def _project_t2(self, t2, actspace):
        """Project and symmetrize T2 amplitudes"""
        self.log.info(
            "Projecting DMET space for MP2 bath (mode= %s, order= %d).", self.project_dmet_mode, self.project_dmet_order
        )
        weights = self._get_dmet_projector_weights(self.dmet_bath.n_dmet)
        weights = hstack(self.fragment.n_frag * [1], weights)
        ovlp = self.fragment.base.get_ovlp()
        c_fragdmet = hstack(self.fragment.c_frag, self.dmet_bath.c_dmet)
        if self.occtype == "occupied":
            rot = dot(actspace.c_active_vir.T, ovlp, c_fragdmet)
            proj = einsum("ix,x,jx->ij", rot, weights, rot)
            if self.project_dmet_order == 1:
                t2 = einsum("xa,ijab->ijxb", proj, t2)
            elif self.project_dmet_order == 2:
                t2 = einsum("xa,yb,ijab->ijxy", proj, proj, t2)
            else:
                raise ValueError
        elif self.occtype == "virtual":
            rot = dot(actspace.c_active_occ.T, ovlp, c_fragdmet)
            proj = einsum("ix,x,jx->ij", rot, weights, rot)
            if self.project_dmet_order == 1:
                t2 = einsum("xi,i...->x...", proj, t2)
            elif self.project_dmet_order == 2:
                t2 = einsum("xi,yj,ij...->xy...", proj, proj, t2)
            else:
                raise ValueError
        t2 = (t2 + t2.transpose(1, 0, 3, 2)) / 2
        return t2

    def make_delta_dm1(self, t2, actspace):
        """Delta MP2 density matrix"""

        if self.project_dmet_order > 0:
            t2 = self._project_t2(t2, actspace)

        # This is equivalent to:
        # do, dv = pyscf.mp.mp2._gamma1_intermediates(mp2, eris=eris)
        # do, dv = -2*do, 2*dv
        if self.occtype == "occupied":
            dm = 2 * einsum("ikab,jkab->ij", t2, t2) - einsum("ikab,jkba->ij", t2, t2)
        elif self.occtype == "virtual":
            dm = 2 * einsum("ijac,ijbc->ab", t2, t2) - einsum("ijac,ijcb->ab", t2, t2)
        assert np.allclose(dm, dm.T)
        return dm

    def make_bno_coeff(self, eris=None):
        """Construct MP2 bath natural orbital coefficients and occupation numbers.

        This routine works for both for spin-restricted and unrestricted.

        Parameters
        ----------
        eris: mp2._ChemistERIs

        Returns
        -------
        c_bno: (n(AO), n(BNO)) array
            Bath natural orbital coefficients.
        n_bno: (n(BNO)) array
            Bath natural orbital occupation numbers.
        """
        t_init = timer()

        actspace_orig = self.get_active_space()
        fock = self.base.get_fock_for_bath()

        # --- Canonicalization [optional]
        if self.canonicalize[0]:
            self.log.debugv("Canonicalizing occupied orbitals")
            c_active_occ, r_occ = self.fragment.canonicalize_mo(actspace_orig.c_active_occ, fock=fock)
        else:
            c_active_occ = actspace_orig.c_active_occ
            r_occ = None
        if self.canonicalize[1]:
            self.log.debugv("Canonicalizing virtual orbitals")
            c_active_vir, r_vir = self.fragment.canonicalize_mo(actspace_orig.c_active_vir, fock=fock)
        else:
            c_active_vir = actspace_orig.c_active_vir
            r_vir = None
        actspace = Cluster.from_coeffs(
            c_active_occ, c_active_vir, actspace_orig.c_frozen_occ, actspace_orig.c_frozen_vir
        )

        t0 = timer()
        t2, ecorr = self._make_t2(actspace, fock, eris=eris)
        t_amps = timer() - t0

        dm = self.make_delta_dm1(t2, actspace)

        # --- Undo canonicalization
        if self.occtype == "occupied" and r_occ is not None:
            dm = self._rotate_dm(dm, r_occ)
        elif self.occtype == "virtual" and r_vir is not None:
            dm = self._rotate_dm(dm, r_vir)
        # --- Diagonalize environment-environment block
        dm = self._dm_take_env(dm)
        t0 = timer()
        r_bno, n_bno = self._diagonalize_dm(dm)
        t_diag = timer() - t0
        c_bno = spinalg.dot(self.c_env, r_bno)
        c_bno = fix_orbital_sign(c_bno)[0]

        self.log.timing(
            "Time MP2 bath:  amplitudes= %s  diagonal.= %s  total= %s",
            *map(time_string, (t_amps, t_diag, (timer() - t_init))),
        )

        return c_bno, n_bno, ecorr


class MP2_1h_BNO_Bath(MP2_BNO_Bath):
    """MP2 bath natural orbitals from amplitudes with a single hole in the cluster.

    The standard MP2 bath (`MP2_BNO_Bath`) uses amplitudes with both holes in the occupied cluster space to construct
    virtual BNOs ("2h"), and with both particles in the virtual cluster space to construct occupied BNOs ("2p").
    Here, only one hole is restricted to the occupied cluster space (K), whereas the second hole (i,j) and both
    particles (a,b,c) span the entire occupied and virtual space, respectively:

        D(ij) = sum(Kab) 2 T(Ki,ab) T(Kj,ab) - T(Ki,ab) T(Kj,ba)
        D(ab) = sum(Kjc) T(Kj,ac) T(Kj,bc) + T(Kj,ca) T(Kj,cb) - [T(Kj,ac) T(Kj,cb) + T(Kj,ca) T(Kj,bc)]/2

    This corresponds to the local natural orbitals (LNOs) of Rolik and Kallay, J. Chem. Phys. 135, 104111 (2011), in the
    form (`lno_type = ["1h", "1h"]`) used by Ye and Berkelbach, J. Chem. Theory Comput. 20, 8948 (2024). The density
    matrices are normalized such that they agree with the ones of `MP2_BNO_Bath`, if the cluster contains all
    occupied orbitals.

    The amplitudes are evaluated with semicanonical orbitals for the occupied cluster space and canonical orbitals
    otherwise. In contrast to `MP2_BNO_Bath`, their evaluation involves the full occupied and virtual space, and thus
    scales with one power of the system size more.
    """

    def get_finite_bath_correction(self, c_active: np.ndarray, c_frozen: np.ndarray) -> float:
        """Not implemented for this bath type."""
        raise NotImplementedError("Finite-bath correction is not implemented for %s" % type(self).__name__)

    def make_bno_coeff(self, eris: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, None]:
        """Construct MP2 bath natural orbital coefficients and occupation numbers.

        Parameters
        ----------
        eris : (n(cluster occ), n(vir), n(occ), n(vir)) array, optional
            Electron-repulsion integrals (Ka|jb), with K in the semicanonical occupied cluster orbitals, and j, a, b
            in the canonical occupied and virtual orbitals of the full system. Default: None.

        Returns
        -------
        c_bno : (n(AO), n(BNO)) array
            Bath natural orbital coefficients.
        n_bno : (n(BNO)) array
            Bath natural orbital occupation numbers.
        ecorr : None
            The MP2 correlation energy is not calculated for this bath type.
        """
        t_init = timer()
        if self.project_dmet_order != 0:
            raise ValueError("%s does not support DMET projection" % type(self).__name__)
        if self.c_buffer is not None:
            raise ValueError("%s does not support buffer orbitals" % type(self).__name__)

        dmet = self.dmet_bath
        frag = self.fragment
        fock = self.base.get_fock_for_bath()
        # Semicanonical orbitals within the occupied cluster space and canonical orbitals for the full system:
        c_loc, _, e_loc = frag.canonicalize_mo(dmet.c_cluster_occ, fock=fock, eigvals=True)
        c_occ, r_occ, e_occ = frag.canonicalize_mo(dmet.c_cluster_occ, dmet.c_env_occ, fock=fock, eigvals=True)
        c_vir, r_vir, e_vir = frag.canonicalize_mo(dmet.c_cluster_vir, dmet.c_env_vir, fock=fock, eigvals=True)
        nloc, nocc, nvir = c_loc.shape[-1], c_occ.shape[-1], c_vir.shape[-1]

        t0 = timer()
        cderi = cderi_loc = cderi_neg = cderi_neg_loc = None
        if eris is None:
            if self.base.has_df:
                r_loc = dot(c_occ.T, self.base.get_ovlp(), c_loc)
                cderi, cderi_neg = self.base.get_cderi((c_occ, c_vir))
                cderi_loc = einsum("Lia,ik->Lka", cderi, r_loc)
                if cderi_neg is not None:
                    cderi_neg_loc = einsum("Lia,ik->Lka", cderi_neg, r_loc)
            else:
                eris = self.base.get_eris_array((c_loc, c_vir, c_occ, c_vir))
        self.log.timingv("Time for AO->MO transformation: %s", time_string(timer() - t0))

        t0 = timer()
        nenv = nocc if self.occtype == "occupied" else nvir
        dm = np.zeros((nenv, nenv))
        eia = e_occ[:, None] - e_vir[None, :]
        blksize = max(int(1e9 / max(nocc * nvir * nvir * 8, 1)), 1)
        for blk in brange(0, nloc, blksize):
            if eris is not None:
                gkjab = eris[blk].transpose(0, 2, 1, 3)
            else:
                gkjab = einsum("Lka,Ljb->kjab", cderi_loc[:, blk], cderi)
                if cderi_neg is not None:
                    gkjab -= einsum("Lka,Ljb->kjab", cderi_neg_loc[:, blk], cderi_neg)
            ekjab = (e_loc[blk, None] - e_vir[None, :])[:, None, :, None] + eia[None, :, None, :]
            t2 = gkjab / ekjab
            if self.occtype == "occupied":
                dm += 2 * einsum("kiab,kjab->ij", t2, t2) - einsum("kiab,kjba->ij", t2, t2)
            else:
                dmx = einsum("kjac,kjcb->ab", t2, t2)
                dm += einsum("kjac,kjbc->ab", t2, t2) + einsum("kjca,kjcb->ab", t2, t2) - (dmx + dmx.T) / 2
        t_amps = timer() - t0

        # --- Undo canonicalization and diagonalize environment-environment block
        dm = self._rotate_dm(dm, r_occ if self.occtype == "occupied" else r_vir)
        dm = self._dm_take_env(dm)
        t0 = timer()
        r_bno, n_bno = self._diagonalize_dm(dm)
        t_diag = timer() - t0
        c_bno = np.dot(dmet.c_env_occ if self.occtype == "occupied" else dmet.c_env_vir, r_bno)
        fix_orbital_sign(c_bno, inplace=True)

        self.log.timing(
            "Time MP2 bath:  amplitudes= %s  diagonal.= %s  total= %s",
            *map(time_string, (t_amps, t_diag, (timer() - t_init))),
        )

        return c_bno, n_bno, None


class UMP2_BNO_Bath(MP2_BNO_Bath, BNO_Bath_UHF):
    def _get_mo_energy(self, fock, actspace):
        c_act_a, c_act_b = actspace.c_active
        mo_energy_a = einsum("ai,ab,bi->i", c_act_a, fock[0], c_act_a)
        mo_energy_b = einsum("ai,ab,bi->i", c_act_b, fock[1], c_act_b)
        return (mo_energy_a, mo_energy_b)

    def _get_eris(self, actspace):
        # We only need the (ov|ov) block for MP2:
        return self.base.get_eris_array_uhf(actspace.c_active_occ, mo_coeff2=actspace.c_active_vir)

    def _get_cderi(self, actspace):
        # We only need the (ov|ov) block for MP2:
        mo_a = [actspace.c_active_occ[0], actspace.c_active_vir[0]]
        mo_b = [actspace.c_active_occ[1], actspace.c_active_vir[1]]
        cderi_a, cderi_neg_a = self.base.get_cderi(mo_a)
        cderi_b, cderi_neg_b = self.base.get_cderi(mo_b)
        return (cderi_a, cderi_b), (cderi_neg_a, cderi_neg_b)

    def _make_t2(self, actspace, fock, eris=None, max_memory=None, blksize=None, energy_only=False):
        """Make T2 amplitudes"""

        if eris is None:
            eris, cderi, cderi_neg = self.get_eris_or_cderi(actspace)
        # (ov|ov)
        if eris is not None:
            assert len(eris) == 3
            assert eris[0].ndim == 4
            assert eris[1].ndim == 4
            assert eris[2].ndim == 4
            nocca, nvira = eris[0].shape[:2]
            noccb, nvirb = eris[2].shape[:2]
        # (L|ov)
        elif cderi is not None:
            assert len(cderi) == 2
            assert cderi[0].ndim == 3
            assert cderi[1].ndim == 3
            nocca, nvira = cderi[0].shape[1:]
            noccb, nvirb = cderi[1].shape[1:]
        else:
            raise ValueError()

        # Fragment projector:
        ovlp = self.base.get_ovlp()
        rfrag = spinalg.dot(spinalg.T(actspace.c_active_occ), ovlp, self.c_frag)

        if not energy_only:
            t2aa = np.empty((nocca, nocca, nvira, nvira))
            t2ab = np.empty((nocca, noccb, nvira, nvirb))
            t2bb = np.empty((noccb, noccb, nvirb, nvirb))
        else:
            t2aa = t2ab = t2bb = None
        mo_energy = self._get_mo_energy(fock, actspace)
        eia_a = mo_energy[0][:nocca, None] - mo_energy[0][None, nocca:]
        eia_b = mo_energy[1][:noccb, None] - mo_energy[1][None, noccb:]

        # Alpha-alpha and Alpha-beta:
        max_memory = max_memory or int(1e9)
        if blksize is None:
            blksize_a = int(max_memory / max(nocca * nvira * nvira * 8, 1))
        else:
            blksize_a = blksize
        ecorr = 0
        for blk in brange(0, nocca, blksize_a):
            # Alpha-alpha
            if eris is not None:
                gijab = eris[0][blk].transpose(0, 2, 1, 3)
            else:
                gijab = einsum("Lia,Ljb->ijab", cderi[0][:, blk], cderi[0])
                if cderi_neg[0] is not None:
                    gijab -= einsum("Lia,Ljb->ijab", cderi_neg[0][:, blk], cderi_neg[0])
            eijab = eia_a[blk][:, None, :, None] + eia_a[None, :, None, :]
            t2blk = gijab / eijab
            t2blk -= t2blk.transpose(0, 1, 3, 2)
            if not energy_only:
                t2aa[blk] = t2blk
            # Projected correlation energy:
            tp = einsum("ix,i...->x...", rfrag[0][blk], t2blk)
            gp = einsum("ix,i...->x...", rfrag[0][blk], gijab)
            ecorr += (einsum("ijab,ijab->", tp, gp) - einsum("ijab,ijba->", tp, gp)) / 4
            # Alpha-beta
            if eris is not None:
                gijab = eris[1][blk].transpose(0, 2, 1, 3)
            else:
                gijab = einsum("Lia,Ljb->ijab", cderi[0][:, blk], cderi[1])
                if cderi_neg[0] is not None:
                    gijab -= einsum("Lia,Ljb->ijab", cderi_neg[0][:, blk], cderi_neg[1])
            eijab = eia_a[blk][:, None, :, None] + eia_b[None, :, None, :]
            t2blk = gijab / eijab
            if not energy_only:
                t2ab[blk] = t2blk
            # Projected correlation energy:
            # Alpha projected:
            tp = einsum("ix,i...->x...", rfrag[0][blk], t2blk)
            gp = einsum("ix,i...->x...", rfrag[0][blk], gijab)
            ecorr += einsum("ijab,ijab->", tp, gp) / 2
            # Beta projected:
            tp = einsum("jx,ij...->ix...", rfrag[1], t2blk)
            gp = einsum("jx,ij...->ix...", rfrag[1], gijab)
            ecorr += einsum("ijab,ijab->", tp, gp) / 2

        # Beta-beta:
        if blksize is None:
            blksize_b = int(max_memory / max(noccb * nvirb * nvirb * 8, 1))
        else:
            blksize_b = blksize
        for blk in brange(0, noccb, blksize_b):
            if eris is not None:
                gijab = eris[2][blk].transpose(0, 2, 1, 3)
            else:
                gijab = einsum("Lia,Ljb->ijab", cderi[1][:, blk], cderi[1])
                if cderi_neg[0] is not None:
                    gijab -= einsum("Lia,Ljb->ijab", cderi_neg[1][:, blk], cderi_neg[1])
            eijab = eia_b[blk][:, None, :, None] + eia_b[None, :, None, :]
            t2blk = gijab / eijab
            t2blk -= t2blk.transpose(0, 1, 3, 2)
            if not energy_only:
                t2bb[blk] = t2blk
            # Projected correlation energy:
            tp = einsum("ix,i...->x...", rfrag[1][blk], t2blk)
            gp = einsum("ix,i...->x...", rfrag[1][blk], gijab)
            ecorr += (einsum("ijab,ijab->", tp, gp) - einsum("ijab,ijba->", tp, gp)) / 4

        return (t2aa, t2ab, t2bb), ecorr

    def _project_t2(self, t2, actspace):
        """Project and symmetrize T2 amplitudes"""
        self.log.info(
            "Projecting DMET space for MP2 bath (mode= %s, order= %d).", self.project_dmet_mode, self.project_dmet_order
        )
        weightsa = self._get_dmet_projector_weights(self.dmet_bath.n_dmet[0])
        weightsb = self._get_dmet_projector_weights(self.dmet_bath.n_dmet[1])
        weightsa = hstack(self.fragment.n_frag[0] * [1], weightsa)
        weightsb = hstack(self.fragment.n_frag[1] * [1], weightsb)

        # Project and symmetrize:
        t2aa, t2ab, t2bb = t2
        ovlp = self.fragment.base.get_ovlp()
        c_fragdmet_a = hstack(self.fragment.c_frag[0], self.dmet_bath.c_dmet[0])
        c_fragdmet_b = hstack(self.fragment.c_frag[1], self.dmet_bath.c_dmet[1])
        if self.occtype == "occupied":
            rota = dot(actspace.c_active_vir[0].T, ovlp, c_fragdmet_a)
            rotb = dot(actspace.c_active_vir[1].T, ovlp, c_fragdmet_b)
            proja = einsum("ix,x,jx->ij", rota, weightsa, rota)
            projb = einsum("ix,x,jx->ij", rotb, weightsb, rotb)
            if self.project_dmet_order == 1:
                t2aa = einsum("xa,ijab->ijxb", proja, t2aa)
                t2bb = einsum("xa,ijab->ijxb", projb, t2bb)
                t2ab = (einsum("xa,ijab->ijxb", proja, t2ab) + einsum("xb,ijab->ijax", projb, t2ab)) / 2
            # Not tested:
            elif self.project_dmet_order == 2:
                t2aa = einsum("xa,yb,ijab->ijxy", proja, proja, t2aa)
                t2bb = einsum("xa,yb,ijab->ijxy", projb, projb, t2bb)
                t2ab = (
                    einsum("xa,yb,ijab->ijxy", proja, projb, t2ab) + einsum("xb,ya,ijab->ijyx", projb, proja, t2ab)
                ) / 2
            else:
                raise ValueError
        elif self.occtype == "virtual":
            rota = dot(actspace.c_active_occ[0].T, ovlp, c_fragdmet_a)
            rotb = dot(actspace.c_active_occ[1].T, ovlp, c_fragdmet_b)
            proja = einsum("ix,x,jx->ij", rota, weightsa, rota)
            projb = einsum("ix,x,jx->ij", rotb, weightsb, rotb)
            if self.project_dmet_order == 1:
                t2aa = einsum("xi,i...->x...", proja, t2aa)
                t2bb = einsum("xi,i...->x...", projb, t2bb)
                t2ab = (einsum("xi,i...->x...", proja, t2ab) + einsum("xj,ij...->ix...", projb, t2ab)) / 2
            # Not tested:
            elif self.project_dmet_order == 2:
                t2aa = einsum("xi,yj,ij...->xy...", proja, proja, t2aa)
                t2bb = einsum("xi,yj,ij...->xy...", projb, projb, t2bb)
                t2ab = (
                    einsum("xi,yj,ij...->xy...", proja, projb, t2ab) + einsum("xj,yi,ij...->yx...", projb, proja, t2ab)
                ) / 2
            else:
                raise ValueError
        t2aa = (t2aa + t2aa.transpose(1, 0, 3, 2)) / 2
        t2bb = (t2bb + t2bb.transpose(1, 0, 3, 2)) / 2
        return (t2aa, t2ab, t2bb)

    def make_delta_dm1(self, t2, actspace):
        """Delta MP2 density matrix"""

        if self.project_dmet_order > 0:
            t2 = self._project_t2(t2, actspace)

        t2aa, t2ab, t2bb = t2
        # Construct occupied-occupied DM
        if self.occtype == "occupied":
            dma = einsum("imef,jmef->ij", t2aa.conj(), t2aa) / 2 + einsum("imef,jmef->ij", t2ab.conj(), t2ab)
            dmb = einsum("imef,jmef->ij", t2bb.conj(), t2bb) / 2 + einsum("mief,mjef->ij", t2ab.conj(), t2ab)
        # Construct virtual-virtual DM
        elif self.occtype == "virtual":
            dma = einsum("mnae,mnbe->ba", t2aa.conj(), t2aa) / 2 + einsum("mnae,mnbe->ba", t2ab.conj(), t2ab)
            dmb = einsum("mnae,mnbe->ba", t2bb.conj(), t2bb) / 2 + einsum("mnea,mneb->ba", t2ab.conj(), t2ab)
        assert np.allclose(dma, dma.T)
        assert np.allclose(dmb, dmb.T)
        return (dma, dmb)


# ================================================================================================ #

#    if self.opts.plot_orbitals:
#        #bins = np.hstack((-np.inf, np.self.logspace(-9, -3, 9-3+1), np.inf))
#        bins = np.hstack((1, np.self.logspace(-3, -9, 9-3+1), -1))
#        for idx, upper in enumerate(bins[:-1]):
#            lower = bins[idx+1]
#            mask = np.self.logical_and((dm_occ > lower), (dm_occ <= upper))
#            if np.any(mask):
#                coeff = c_rot[:,mask]
#                self.log.info("Plotting MP2 bath density between %.0e and %.0e containing %d orbitals." % (upper, lower, coeff.shape[-1]))
#                dm = np.dot(coeff, coeff.T)
#                dset_idx = (4001 if kind == "occ" else 5001) + idx
#                self.cubefile.add_density(dm, dset_idx=dset_idx)
