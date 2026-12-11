"""Embedded wave function (EWF) method
Author: Max Nusspickel
email:  max.nusspickel@gmail.com
"""

import pyscf
import pyscf.scf
import pyscf.pbc.scf
import vayesta
from vayesta.core import vlog

# from .ewf import EWF as REWF
from vayesta.ewf.ewf import REWF
from vayesta.ewf.uewf import UEWF

log = vlog.getLogger(__name__)


def EWF(mf, *args, **kwargs):
    """Determine restricted or unrestricted by inspection of mean-field object"""
    # Before the constructor, such that the warning below is part of the output
    vayesta._ensure_setup()
    if isinstance(mf, (pyscf.scf.uhf.UHF, pyscf.pbc.scf.uhf.UHF, pyscf.pbc.scf.kuhf.KUHF)):
        return UEWF(mf, *args, **kwargs)
    elif isinstance(mf, (pyscf.scf.rohf.ROHF, pyscf.pbc.scf.rohf.ROHF, pyscf.pbc.scf.krohf.KROHF)):
        log.warning("Converting ROHF reference to UHF")
        return UEWF(mf.to_uhf(), *args, **kwargs)
    return REWF(mf, *args, **kwargs)
