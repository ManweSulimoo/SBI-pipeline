"""
halos.py -- Fonction de masse et biais des halos, confiés à CCL (pyccl.halos), en unités h.

    "tinker"  : Tinker et al. (2008) pour n(M), Tinker et al. (2010) pour b(M), masses « 200m ».
                Calibré sur des simulations N-corps : le choix standard des analyses récentes (défaut).
    "sheth99" : Sheth & Tormen (1999), masses « friends-of-friends ».
"""
import numpy as np
import pyccl as ccl

from .config import H
from .cosmo import scale_factor

_MODELS = {
    "tinker": (ccl.halos.MassFuncTinker08, ccl.halos.HaloBiasTinker10, "200m"),
    "sheth99": (ccl.halos.MassFuncSheth99, ccl.halos.HaloBiasSheth99, "fof"),
}


def mass_function_and_bias(cosmo, log10m, z, model="tinker"):
    """dn/dlog10M [(Mpc/h)^-3] et biais b(M) des halos de masse 10**log10m [Msun/h] au redshift z.
    CCL travaille en Msun et Mpc^-3 : M_CCL = M / h et dn/dlog10M = (dn/dlog10M)_CCL / h^3."""
    mf_cls, bias_cls, mass_def = _MODELS[model]
    m = 10 ** np.asarray(log10m, dtype=float) / H
    a = float(scale_factor(z))
    return mf_cls(mass_def=mass_def)(cosmo, m, a) / H ** 3, bias_cls(mass_def=mass_def)(cosmo, m, a)
