import unittest

import numpy as np
import vayesta.ewf
from vayesta.core.bath import DMET_Bath
from vayesta.core.bath import EwDMET_Bath
from vayesta.core.bath import MP2_Bath, MP2_1h_Bath, RPA_Bath
from vayesta.core.qemb import Embedding
from vayesta.core.qemb import UEmbedding
from vayesta.tests.common import TestCase
from vayesta.tests import testsystems


class EwDMET_Bath_Test(TestCase):
    def test_ewdmet_bath(self):
        """The EwDMET bath of order k reproduces the fragment moments of the Fock matrix
        (projected into the occupied or virtual environment) up to order 2k+1."""
        mf = testsystems.ethanol_ccpvdz.rhf()

        emb = Embedding(mf)
        with emb.iao_fragmentation() as f:
            frag = f.add_atomic_fragment(0)
        dmet_bath = DMET_Bath(frag, dmet_threshold=1e-8)
        dmet_bath.kernel()

        fock = mf.get_fock()
        c_frag = frag.c_frag
        nfrag = c_frag.shape[-1]

        def get_moments(c, nmom):
            f = np.linalg.multi_dot((c.T, fock, c))
            moms = [np.eye(f.shape[0])]
            for n in range(1, nmom):
                moms.append(np.dot(moms[-1], f))
            return np.asarray([m[:nfrag, :nfrag] for m in moms])

        for occtype in ("occupied", "virtual"):
            c_env = dmet_bath.c_env_occ if occtype == "occupied" else dmet_bath.c_env_vir
            mom_full = get_moments(np.hstack((c_frag, c_env)), 10)
            ewdmet_bath = EwDMET_Bath(frag, dmet_bath, occtype, max_order=4)
            for kmax in range(0, 4):
                c_bath = ewdmet_bath.get_bath(kmax)[0]
                c_cluster = np.hstack((c_frag, c_bath))
                n_cluster = c_cluster.shape[-1]
                self.assertAllclose(np.linalg.multi_dot((c_cluster.T, mf.get_ovlp(), c_cluster)), np.eye(n_cluster))
                mom_cluster = get_moments(c_cluster, 2 * kmax + 2)
                self.assertAllclose(mom_cluster, mom_full[: 2 * kmax + 2], atol=1e-7, rtol=1e-7)


class MP2_BNO_Test(TestCase):
    def test_bno_Bath(self):
        rhf = testsystems.ethanol_ccpvdz.rhf()

        remb = Embedding(rhf)
        with remb.iao_fragmentation() as f:
            rfrag = f.add_atomic_fragment("O")
        rdmet_bath = DMET_Bath(rfrag)
        rdmet_bath.kernel()
        rbno_bath_occ = MP2_Bath(rfrag, rdmet_bath, occtype="occupied")
        rbno_bath_vir = MP2_Bath(rfrag, rdmet_bath, occtype="virtual")

        uhf = testsystems.ethanol_ccpvdz.uhf()
        uemb = UEmbedding(uhf)
        with uemb.iao_fragmentation() as f:
            ufrag = f.add_atomic_fragment("O")
        udmet_bath = DMET_Bath(ufrag)
        udmet_bath.kernel()
        ubno_bath_occ = MP2_Bath(ufrag, udmet_bath, occtype="occupied")
        ubno_bath_vir = MP2_Bath(ufrag, udmet_bath, occtype="virtual")

        # Check maximum, minimum, and mean occupations
        n_occ_max = 0.005243099445814127
        n_occ_min = 2.9822620128851076e-06
        n_occ_mean = 0.0018101294711391177
        n_vir_max = 0.00828117541051843
        n_vir_min = 2.0353121374248057e-09
        n_vir_mean = 0.0005582689971478813
        # RHF
        self.assertAlmostEqual(np.amax(rbno_bath_occ.occup), n_occ_max)
        self.assertAlmostEqual(np.amin(rbno_bath_occ.occup), n_occ_min)
        self.assertAlmostEqual(np.mean(rbno_bath_occ.occup), n_occ_mean)
        self.assertAlmostEqual(np.amax(rbno_bath_vir.occup), n_vir_max)
        self.assertAlmostEqual(np.amin(rbno_bath_vir.occup), n_vir_min)
        self.assertAlmostEqual(np.mean(rbno_bath_vir.occup), n_vir_mean)
        # UHF
        self.assertAlmostEqual(np.amax(ubno_bath_occ.occup[0]), n_occ_max)
        self.assertAlmostEqual(np.amax(ubno_bath_occ.occup[1]), n_occ_max)
        self.assertAlmostEqual(np.amin(ubno_bath_occ.occup[0]), n_occ_min)
        self.assertAlmostEqual(np.amin(ubno_bath_occ.occup[1]), n_occ_min)
        self.assertAlmostEqual(np.mean(ubno_bath_occ.occup[0]), n_occ_mean)
        self.assertAlmostEqual(np.mean(ubno_bath_occ.occup[1]), n_occ_mean)
        self.assertAlmostEqual(np.amax(ubno_bath_vir.occup[0]), n_vir_max)
        self.assertAlmostEqual(np.amax(ubno_bath_vir.occup[1]), n_vir_max)
        self.assertAlmostEqual(np.amin(ubno_bath_vir.occup[0]), n_vir_min)
        self.assertAlmostEqual(np.amin(ubno_bath_vir.occup[1]), n_vir_min)
        self.assertAlmostEqual(np.mean(ubno_bath_vir.occup[0]), n_vir_mean)
        self.assertAlmostEqual(np.mean(ubno_bath_vir.occup[1]), n_vir_mean)

        # Compare RHF and UHF
        self.assertAllclose(rbno_bath_occ.occup, ubno_bath_occ.occup[0])
        self.assertAllclose(rbno_bath_occ.occup, ubno_bath_occ.occup[1])
        self.assertAllclose(rbno_bath_vir.occup, ubno_bath_vir.occup[0])
        self.assertAllclose(rbno_bath_vir.occup, ubno_bath_vir.occup[1])

    def test_project_dmet(self):
        rhf = testsystems.ethanol_ccpvdz.rhf()
        uhf = testsystems.ethanol_ccpvdz.uhf()

        remb = Embedding(rhf)
        with remb.iao_fragmentation() as f:
            rfrag = f.add_atomic_fragment("O")
        rdmet_bath = DMET_Bath(rfrag)
        rdmet_bath.kernel()
        rbno_bath_occ = MP2_Bath(rfrag, rdmet_bath, project_dmet="linear", occtype="occupied")
        rbno_bath_vir = MP2_Bath(rfrag, rdmet_bath, project_dmet="linear", occtype="virtual")

        uemb = UEmbedding(uhf)
        with uemb.iao_fragmentation() as f:
            ufrag = f.add_atomic_fragment("O")
        udmet_bath = DMET_Bath(ufrag)
        udmet_bath.kernel()
        ubno_bath_occ = MP2_Bath(ufrag, udmet_bath, project_dmet="linear", occtype="occupied")
        ubno_bath_vir = MP2_Bath(ufrag, udmet_bath, project_dmet="linear", occtype="virtual")

        # Check maximum, minimum, and mean occupations
        n_occ_mean = 7.377564076299791e-05
        n_vir_mean = 0.0005062785110509356
        # RHF
        self.assertAlmostEqual(np.mean(rbno_bath_occ.occup), n_occ_mean)
        self.assertAlmostEqual(np.mean(rbno_bath_vir.occup), n_vir_mean)
        # UHF
        self.assertAlmostEqual(np.mean(ubno_bath_occ.occup[0]), n_occ_mean)
        self.assertAlmostEqual(np.mean(ubno_bath_occ.occup[1]), n_occ_mean)
        self.assertAlmostEqual(np.mean(ubno_bath_vir.occup[0]), n_vir_mean)
        self.assertAlmostEqual(np.mean(ubno_bath_vir.occup[1]), n_vir_mean)
        # Compare RHF and UHF
        self.assertAllclose(rbno_bath_occ.occup, ubno_bath_occ.occup[0])
        self.assertAllclose(rbno_bath_occ.occup, ubno_bath_occ.occup[1])
        self.assertAllclose(rbno_bath_vir.occup, ubno_bath_vir.occup[0])
        self.assertAllclose(rbno_bath_vir.occup, ubno_bath_vir.occup[1])


class MP2_1h_BNO_Test(TestCase):
    def _get_reference_occup(self, emb: Embedding, dmet_bath: DMET_Bath, occtype: str) -> np.ndarray:
        """BNO occupations from (Ka|jb) integrals, with a single hole (K) in the occupied cluster space."""
        mf = emb.mf
        ovlp, fock = mf.get_ovlp(), mf.get_fock()
        nocc = np.count_nonzero(mf.mo_occ > 0)
        c_occ, c_vir = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
        e_occ, e_vir = mf.mo_energy[:nocc], mf.mo_energy[nocc:]
        c_loc = dmet_bath.c_cluster_occ
        e_loc, r_loc = np.linalg.eigh(np.linalg.multi_dot((c_loc.T, fock, c_loc)))
        c_loc = np.dot(c_loc, r_loc)
        g = emb.get_eris_array((c_loc, c_vir, c_occ, c_vir)).transpose(0, 2, 1, 3)
        e_kjab = (
            e_loc[:, None, None, None]
            + e_occ[None, :, None, None]
            - e_vir[None, None, :, None]
            - e_vir[None, None, None, :]
        )
        t = g / e_kjab
        if occtype == "occupied":
            dm = 2 * np.einsum("kiab,kjab->ij", t, t) - np.einsum("kiab,kjba->ij", t, t)
            c_mo, c_env = c_occ, dmet_bath.c_env_occ
        else:
            # Average of the density matrices with the cluster hole in the first and in the second position:
            tx = t.transpose(0, 1, 3, 2)
            dm = np.einsum("kjac,kjbc->ab", t, 2 * t - tx) / 2 + np.einsum("kjac,kjbc->ab", tx, 2 * tx - t) / 2
            c_mo, c_env = c_vir, dmet_bath.c_env_vir
        r_env = np.linalg.multi_dot((c_env.T, ovlp, c_mo))
        return np.linalg.eigvalsh(np.linalg.multi_dot((r_env, dm, r_env.T)))[::-1]

    def test_occupations(self):
        """Compare to occupations from explicitly constructed amplitudes, with and without density fitting."""
        for system in (testsystems.water_ccpvdz, testsystems.water_ccpvdz_df):
            emb = Embedding(system.rhf())
            with emb.iao_fragmentation() as f:
                frag = f.add_atomic_fragment("O")
            dmet_bath = DMET_Bath(frag)
            dmet_bath.kernel()
            for occtype in ("occupied", "virtual"):
                bath = MP2_1h_Bath(frag, dmet_bath, occtype=occtype)
                c_env = dmet_bath.c_env_occ if occtype == "occupied" else dmet_bath.c_env_vir
                self.assertAllclose(bath.occup, self._get_reference_occup(emb, dmet_bath, occtype), atol=1e-10)
                self.assertEqual(bath.coeff.shape, c_env.shape)
                self.assertAllclose(
                    np.linalg.multi_dot((bath.coeff.T, emb.get_ovlp(), bath.coeff)), np.eye(c_env.shape[-1])
                )
                self.assertTrue(np.all(bath.occup > -1e-12))

    def test_complete_occupied_cluster(self):
        """If the cluster contains all occupied orbitals, the 1h and 2h virtual density matrices are identical."""
        emb = Embedding(testsystems.water_ccpvdz_df.rhf())
        with emb.iao_fragmentation() as f:
            frag = f.add_atomic_fragment([0, 1, 2])
        dmet_bath = DMET_Bath(frag)
        dmet_bath.kernel()
        self.assertEqual(dmet_bath.c_env_occ.shape[-1], 0)
        bath_1h = MP2_1h_Bath(frag, dmet_bath, occtype="virtual")
        bath_2h = MP2_Bath(frag, dmet_bath, occtype="virtual")
        self.assertAllclose(bath_1h.occup, bath_2h.occup, atol=1e-10)

    def test_ewf(self):
        """Embedded CCSD with a truncated and with the complete bath."""
        mf = testsystems.water_ccpvdz_df.rhf()
        emb = vayesta.ewf.EWF(mf, bath_options=dict(bathtype="mp2-1h", threshold=1e-4))
        emb.kernel()
        self.assertAllclose(emb.e_corr, -0.2106668371, atol=1e-6)
        self.assertEqual([x.cluster.norb_active for x in emb.fragments], [23, 15, 15])
        emb = vayesta.ewf.EWF(mf, bath_options=dict(bathtype="mp2-1h", threshold=-1))
        emb.kernel()
        self.assertAllclose(emb.e_corr, testsystems.water_ccpvdz_df.rccsd().e_corr, atol=1e-6)

    def test_not_implemented(self):
        emb = Embedding(testsystems.water_ccpvdz_df.rhf())
        with emb.iao_fragmentation() as f:
            frag = f.add_atomic_fragment("O")
        dmet_bath = DMET_Bath(frag)
        dmet_bath.kernel()
        bath = MP2_1h_Bath(frag, dmet_bath, occtype="virtual")
        with self.assertRaises(NotImplementedError):
            bath.get_finite_bath_correction(dmet_bath.c_cluster_vir, bath.coeff)
        with self.assertRaises(ValueError):
            MP2_1h_Bath(frag, dmet_bath, occtype="virtual", project_dmet_order=1)
        uemb = UEmbedding(testsystems.water_ccpvdz_df.uhf())
        with uemb.iao_fragmentation() as f:
            ufrag = f.add_atomic_fragment("O")
        udmet_bath = DMET_Bath(ufrag)
        udmet_bath.kernel()
        with self.assertRaises(NotImplementedError):
            MP2_1h_Bath(ufrag, udmet_bath, occtype="virtual")


class RPA_Test(TestCase):
    def test_bno_Bath(self):
        rhf = testsystems.ethanol_631g_df.rhf()

        remb = Embedding(rhf)
        with remb.iao_fragmentation() as f:
            rfrag = f.add_atomic_fragment("O")
        rdmet_bath = DMET_Bath(rfrag)
        rdmet_bath.kernel()
        rbno_bath_occ = RPA_Bath(rfrag, rdmet_bath, occtype="occupied")
        rbno_bath_vir = RPA_Bath(rfrag, rdmet_bath, occtype="virtual")

        # Check maximum, minimum, and mean occupations
        n_occ_max = 0.008502908095347851
        n_occ_min = 0.000007766938370992
        n_occ_mean = 0.002300040902721369
        n_vir_max = 0.056091218249012025
        n_vir_min = 0.000122187516348096
        n_vir_mean = 0.009570044321105821

        # RHF
        self.assertAlmostEqual(np.amax(rbno_bath_occ.occup), n_occ_max)
        self.assertAlmostEqual(np.amin(rbno_bath_occ.occup), n_occ_min)
        self.assertAlmostEqual(np.mean(rbno_bath_occ.occup), n_occ_mean)
        self.assertAlmostEqual(np.amax(rbno_bath_vir.occup), n_vir_max)
        self.assertAlmostEqual(np.amin(rbno_bath_vir.occup), n_vir_min)
        self.assertAlmostEqual(np.mean(rbno_bath_vir.occup), n_vir_mean)


if __name__ == "__main__":
    print("Running %s" % __file__)
    unittest.main()
