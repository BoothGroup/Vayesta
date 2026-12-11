"""Extended Density Matrix Embedding Theory (EDMET) method
Author: Charles Scott
email:  cjcargillscott@gmail.com
"""

import pyscf
import pyscf.scf
import pyscf.pbc.scf
import vayesta
from vayesta.core import vlog

from vayesta.edmet.edmet import REDMET
from vayesta.edmet.uedmet import UEDMET

log = vlog.getLogger(__name__)


def EDMET(mf, *args, **kwargs):
    """Determine restricted or unrestricted by inspection of mean-field object"""
    # Before the constructor, such that the warning below is part of the output
    vayesta._ensure_setup()
    if isinstance(mf, (pyscf.scf.uhf.UHF, pyscf.pbc.scf.uhf.UHF, pyscf.pbc.scf.kuhf.KUHF)):
        return UEDMET(mf, *args, **kwargs)
    elif isinstance(mf, (pyscf.scf.rohf.ROHF, pyscf.pbc.scf.rohf.ROHF, pyscf.pbc.scf.krohf.KROHF)):
        log.warning("Converting ROHF reference to UHF")
        return UEDMET(mf.to_uhf(), *args, **kwargs)
    return REDMET(mf, *args, **kwargs)
