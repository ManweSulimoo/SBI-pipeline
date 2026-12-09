"""
cosmo.py -- La cosmologie, confiée à CCL (pyccl), en unités h.

On construit un objet `cosmo` par jeu de paramètres (CCL y met en cache distances, croissance et
P(k)), puis on l'interroge. P(k) linéaire d'Eisenstein & Hu (1998), oscillations baryoniques incluses ;
"boltzmann_camb" pour le calcul exact par CAMB.
"""
import numpy as np
import pyccl as ccl

from .config import H, N_S, OMEGA_B

C_KMS = 299792.458                     # vitesse de la lumière [km/s]


def make_cosmo(om, s8, transfer="eisenstein_hu"):
    """Cosmologie LCDM plate pour (Omega_m, sigma_8)."""
    return ccl.Cosmology(Omega_c=om - OMEGA_B, Omega_b=OMEGA_B, h=H, n_s=N_S, sigma8=s8,
                         transfer_function=transfer, matter_power_spectrum="linear")


def scale_factor(z):
    return 1.0 / (1.0 + np.asarray(z, dtype=float))


def comoving_distance(cosmo, z):
    """chi(z) [Mpc/h]."""
    return ccl.comoving_radial_distance(cosmo, scale_factor(z)) * H


def dvdz(cosmo, z):
    """Volume comobile par unité de redshift et de stéradian, dV/dz/dOmega = chi^2 c / H(z) [(Mpc/h)^3 / sr]."""
    z = np.asarray(z, dtype=float)
    return comoving_distance(cosmo, z) ** 2 * C_KMS / (ccl.h_over_h0(cosmo, scale_factor(z)) * 100.0)


def p_lin(cosmo, k, z=0.0):
    """P_lin(k, z) [(Mpc/h)^3] pour k en h/Mpc."""
    return ccl.linear_matter_power(cosmo, np.asarray(k, dtype=float) * H, float(scale_factor(z))) * H ** 3
