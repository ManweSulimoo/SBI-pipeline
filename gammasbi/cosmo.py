"""
cosmo.py -- The cosmology, delegated to CCL (pyccl), in h units.

One `cosmo` object is built per parameter set (CCL caches distances, growth and P(k) in it),
then queried. Linear P(k) of Eisenstein & Hu (1998), baryon oscillations included;
"boltzmann_camb" for the exact computation by CAMB.
"""
import numpy as np
import pyccl as ccl

from .config import H, N_S, OMEGA_B

C_KMS = 299792.458                     # speed of light [km/s]


def make_cosmo(om, s8, transfer="eisenstein_hu"):
    """Flat LCDM cosmology for (Omega_m, sigma_8); h, n_s and Omega_b are fixed in config.py.

    Args:
        om (float): Omega_m, total matter density (baryons included).
        s8 (float): sigma_8.
        transfer (str): CCL transfer function, "eisenstein_hu" or "boltzmann_camb" (exact, needs CAMB).

    Returns:
        pyccl.Cosmology: the cosmology, with a linear matter power spectrum.
    """
    return ccl.Cosmology(Omega_c=om - OMEGA_B, Omega_b=OMEGA_B, h=H, n_s=N_S, sigma8=s8,
                         transfer_function=transfer, matter_power_spectrum="linear")


def scale_factor(z):
    """Scale factor a = 1 / (1 + z), float or array like z."""
    return 1.0 / (1.0 + np.asarray(z, dtype=float))


def comoving_distance(cosmo, z):
    """chi(z) [Mpc/h]."""
    return ccl.comoving_radial_distance(cosmo, scale_factor(z)) * H


def dvdz(cosmo, z):
    """Comoving volume per unit redshift and per steradian, dV/dz/dOmega = chi^2 c / H(z) [(Mpc/h)^3 / sr]."""
    z = np.asarray(z, dtype=float)
    return comoving_distance(cosmo, z) ** 2 * C_KMS / (ccl.h_over_h0(cosmo, scale_factor(z)) * 100.0)


def p_lin(cosmo, k, z=0.0):
    """P_lin(k, z) [(Mpc/h)^3] for k in h/Mpc."""
    return ccl.linear_matter_power(cosmo, np.asarray(k, dtype=float) * H, float(scale_factor(z))) * H ** 3
