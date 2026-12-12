"""
halos.py -- Halo mass function and bias, delegated to CCL (pyccl.halos), in h units.

    "tinker"  : Tinker et al. (2008) for n(M), Tinker et al. (2010) for b(M), "200m" masses.
                Calibrated on N-body simulations: the standard choice of recent analyses (default).
    "sheth99" : Sheth & Tormen (1999), "friends-of-friends" masses.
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
    """dn/dlog10M [(Mpc/h)^-3] and bias b(M) of the halos of mass 10**log10m [Msun/h] at redshift z.

    CCL works in Msun and Mpc^-3: M_CCL = M / h and dn/dlog10M = (dn/dlog10M)_CCL / h^3.

    Args:
        cosmo (pyccl.Cosmology): cosmology.
        log10m (float or np.ndarray): log10 of the halo masses [Msun/h].
        z (float): redshift.
        model (str): "tinker" (Tinker 2008/2010, 200m masses) or "sheth99" (Sheth & Tormen 1999, FoF masses).

    Returns:
        tuple: (dn/dlog10M [(Mpc/h)^-3], b), two arrays of the shape of log10m.
    """
    mf_cls, bias_cls, mass_def = _MODELS[model]
    m = 10 ** np.asarray(log10m, dtype=float) / H
    a = float(scale_factor(z))
    return mf_cls(mass_def=mass_def)(cosmo, m, a) / H ** 3, bias_cls(mass_def=mass_def)(cosmo, m, a)
