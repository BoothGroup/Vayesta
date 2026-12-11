import numpy as np
import pyscf
import pyscf.gto
import pyscf.scf
import vayesta
import vayesta.ewf
from dyson.expressions import CCSD


mol = pyscf.gto.Mole()
mol.atom = """
O  0.0000   0.0000   0.1173
H  0.0000   0.7572  -0.4692
H  0.0000  -0.7572  -0.4692
"""
mol.basis = "sto-6g"
mol.output = "pyscf.txt"
mol.build()

# Hartree-Fock
mf = pyscf.scf.RHF(mol)
mf.kernel()

# Number of hole and particle moments of the Green's function
nmom = (4, 4)

# Embedded CCSD with complete bath
# The option n_moments calculates the spectral moments of each cluster (requires dyson)
emb = vayesta.ewf.EWF(mf, bath_options=dict(bathtype="full"), solver_options=dict(n_moments=nmom))
emb.kernel()

# Reference full system CCSD moments:
th = CCSD.hole.from_mf(mf).build_gf_moments(nmom[0])
tp = CCSD.particle.from_mf(mf).build_gf_moments(nmom[1])

# With a complete bath, each cluster spans the full system. The moments of each cluster,
# transformed from the cluster basis to the MO basis, then agree with the full system moments.
for x in emb.fragments:
    th_x, tp_x = x.results.moms
    cx = x.get_overlap("mo|cluster")
    th_x = np.einsum("pP,qQ,nPQ->npq", cx, cx, th_x)
    tp_x = np.einsum("pP,qQ,nPQ->npq", cx, cx, tp_x)
    print("Fragment %s:" % x.name)
    for n in range(nmom[0]):
        print("  Hole moment %d:     max. error = %.2e" % (n, abs(th_x[n] - th[n]).max()))
    for n in range(nmom[1]):
        print("  Particle moment %d: max. error = %.2e" % (n, abs(tp_x[n] - tp[n]).max()))
