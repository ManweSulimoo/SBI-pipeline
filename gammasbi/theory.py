"""
theory.py -- mu(theta) : la prédiction analytique des spectres (halo model + Limber, CCL).

Pour chaque carte (bandes gamma, deux bins de galaxies) :
    C_ell^XY = f_X f_Y B_X B_Y [ C_ell^2-halo + terme de Poisson des sources ]       (pixwin^2 sur le 2-halo)
  * 2-halo (Limber) : C_ell = int dchi W_X W_Y / chi^2 b_X b_Y P_lin(ell / chi), par ccl.angular_cl,
    un traceur par carte. Pour le gamma, noyau dI/dz et biais b_gamma(z) (moyenne de b(M) pondérée
    par le flux) : la même structure qu'un traceur de galaxies ;
  * Poisson des sources (gamma x gamma seulement, toutes bandes, plat en ell) : int dV n F^2 / I^2 ;
  * f_b, B_b : fraction extragalactique et PSF de la bande (instrument), 1 pour les galaxies.
Les sources résolues (F > flux_cut, masquées) sont retirées du noyau et du terme de Poisson.
Sans bruit ni avant-plan : ceux-ci sont estimés sur les données (bruit) ou marginalisés (avant-plan).
"""
import healpy as hp
import numpy as np
import pyccl as ccl

from .config import GAL_BIN_EDGES, LMAX, LOG10M, NSIDE, Z_MAX, Z_MIN
from .cosmo import comoving_distance, dvdz, make_cosmo
from .halos import mass_function_and_bias
from .instrument import band_beams, band_feg

N_GAL_BINS = len(GAL_BIN_EDGES) - 1


def gamma_kernel(cosmo, lmmin, alpha, z=None, model="tinker", flux_cut=None):
    """D'où vient l'émission gamma. Renvoie (z, dI/dz, b_gamma(z), poisson [sr]).
    Un halo M > M_min émet L = (M / M_min)^alpha, de flux F = L / (chi (1 + z))^2 (unités du code)."""
    z = np.linspace(Z_MIN, Z_MAX, 200) if z is None else z
    chi, dv = comoving_distance(cosmo, z), dvdz(cosmo, z)
    lum = np.where(LOG10M >= lmmin, 10 ** (alpha * (LOG10M - lmmin)), 0.0)
    dlog = LOG10M[1] - LOG10M[0]
    dIdz, bz, f2 = np.zeros_like(z), np.zeros_like(z), np.zeros_like(z)
    for i, zi in enumerate(z):
        dn, b = mass_function_and_bias(cosmo, LOG10M, zi, model)
        flux = lum / (chi[i] * (1 + zi)) ** 2
        if flux_cut is not None:
            flux = np.where(flux > flux_cut, 0.0, flux)
        w = dn * dlog * flux
        dIdz[i] = dv[i] * w.sum()
        bz[i] = (w * b).sum() / w.sum()
        f2[i] = dv[i] * (dn * dlog * flux ** 2).sum()
    return z, dIdz, bz, np.trapezoid(f2, z) / np.trapezoid(dIdz, z) ** 2


def galaxy_dndz(z, gal_bin):
    """n(z) du bin gal_bin : uniforme entre ses bords, normalisé à 1."""
    z0, z1 = GAL_BIN_EDGES[gal_bin], GAL_BIN_EDGES[gal_bin + 1]
    return np.where((z >= z0) & (z <= z1), 1.0 / (z1 - z0), 0.0)


def map_names(nb):
    return [f"g{k}" for k in range(nb)] + [f"G{j + 1}" for j in range(N_GAL_BINS)]


def pair_names(nb):
    """Paires de cartes (a, b, i, j) dans l'ordre des résumés : bandes gamma, puis galaxies."""
    m = map_names(nb)
    return [(m[i], m[j], i, j) for i in range(len(m)) for j in range(i, len(m))]


def theory_cls(theta, flux_cut=None, lmax=LMAX, nside=NSIDE, model="tinker", beams=None, cosmo=None):
    """mu(theta) pour toutes les paires. Renvoie ({"g0g1": C_ell, ...} pour ell = 0..lmax, infos)."""
    om, s8, lmmin, alpha, bg, _ = [float(t) for t in theta]
    cosmo = make_cosmo(om, s8) if cosmo is None else cosmo
    beams = band_beams(lmax) if beams is None else beams
    ell = np.arange(2, lmax + 1)
    z, dIdz, bz, poisson = gamma_kernel(cosmo, lmmin, alpha, model=model, flux_cut=flux_cut)
    r = 1.0
    if flux_cut is not None:
        z0, dIdz0, _, _ = gamma_kernel(cosmo, lmmin, alpha, model=model)
        r = np.trapezoid(dIdz, z) / np.trapezoid(dIdz0, z0)
    f_b = band_feg(theta, r)
    tr = {"g": ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z, dIdz), bias=(z, bz))}
    zg = np.linspace(Z_MIN, Z_MAX, 400)
    for j in range(N_GAL_BINS):
        tr[f"G{j + 1}"] = ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(zg, galaxy_dndz(zg, j)),
                                                 bias=(zg, np.full_like(zg, bg)))
    pw2 = hp.pixwin(nside, lmax=lmax)[2:] ** 2
    base = {}
    out = {}
    for a, b, _, _ in pair_names(len(beams)):
        ta, tb = ("g" if a[0] == "g" else a), ("g" if b[0] == "g" else b)
        if (ta, tb) not in base:
            base[(ta, tb)] = ccl.angular_cl(cosmo, tr[ta], tr[tb], ell) * pw2
        cl = base[(ta, tb)].copy()
        amp = 1.0
        for x in (a, b):
            if x[0] == "g":
                amp = amp * f_b[int(x[1:])] * beams[int(x[1:])][2:]
        cl = cl * amp + (poisson * amp if a[0] == "g" and b[0] == "g" else 0.0)
        out[a + b] = np.concatenate([[0.0, 0.0], cl])
    return out, {"f_b": f_b, "r": r, "poisson": poisson}
