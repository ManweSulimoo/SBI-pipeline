"""
instrument.py -- Ce que Fermi-LAT voit du ciel simulé : bandes d'énergie, PSF, exposition,
avant-plan galactique, photons.

    ciel_b    = (1 - f_iso) I_eg / <I_eg> + f_iso + A_fg,b x avant-plan
    photons_b ~ Poisson( n_b x exposition x [ciel_b lissé par la PSF de la bande] / (1 + A_fg,b) )

  * bandes 1-2.5-6-15-100 GeV ; les photons suivent E^-2.3 (70 % dans la première bande, 3 % dans la
    dernière). La PSF rétrécit avec l'énergie : les hautes énergies voient les petites échelles,
    avec peu de photons ;
  * PSF : theta_68(E) = [ (5 deg (E / 100 MeV)^-0.8)^2 + (0.1 deg)^2 ]^1/2, forme gaussienne,
    moyennée sur les énergies de la bande. Approximation des IRF Pass 8 (fonctions de King en réalité) ;
  * exposition : 1 + 0.15 sin(déclinaison) (approximation de la carte gtexpcube2) ;
  * avant-plan : gabarit lisse en latitude (connu) x (1 + 0.3 g), g champ gaussien en ell^-3 (inconnu),
    amplitude A_fg dans la bande 1 et spectre E^-2.7 (approximation du modèle gll_iem).
    Variantes hors modèle pour les tests de mauvaise spécification : "bubble" (deux lobes au-dessus
    et au-dessous du centre galactique), "bright_ps" (12 sources brillantes oubliées par le masque) ;
    "flat" (avant-plan uniforme : même dilution, aucune structure) pour les diagnostics.
"""
import healpy as hp
import numpy as np

from .config import B_CUT_DEG, E_BANDS, EXPOSURE_DIPOLE, F_ISO, GAMMA_EG, GAMMA_FG, LMAX, NSIDE, PHOTONS_PER_SR

NB = len(E_BANDS) - 1


# ---------------------------------------------------------------- bandes d'énergie et PSF
def theta68_deg(e_gev):
    """Rayon contenant 68 % des photons d'une source ponctuelle [deg] (approximation Pass 8)."""
    return np.hypot(5.0 * (np.asarray(e_gev) / 0.1) ** -0.8, 0.1)


def band_fraction(index, edges=E_BANDS):
    """Fraction des photons d'un spectre E^-index dans chaque bande."""
    f = edges[:-1] ** (1 - index) - edges[1:] ** (1 - index)
    return f / (edges[0] ** (1 - index) - edges[-1] ** (1 - index))


def band_photons_per_pixel(nside=NSIDE):
    return PHOTONS_PER_SR * hp.nside2pixarea(nside) * band_fraction(GAMMA_EG)


def band_beams(lmax=LMAX, edges=E_BANDS, index=GAMMA_EG, n_e=50):
    """B_ell de chaque bande : beam gaussien de theta_68(E) moyenné sur la bande, pondéré par le
    nombre de photons. Tableau (NB, lmax + 1)."""
    ell = np.arange(lmax + 1)
    out = np.zeros((len(edges) - 1, lmax + 1))
    for b, (e0, e1) in enumerate(zip(edges[:-1], edges[1:])):
        e = np.geomspace(e0, e1, n_e)
        w = e ** (1 - index)                                    # dN/dlnE
        sigma = np.deg2rad(theta68_deg(e)) / 1.515              # gaussienne 2D : theta_68 = 1.515 sigma
        out[b] = (w[:, None] * np.exp(-0.5 * np.outer(sigma ** 2, ell * (ell + 1)))).sum(0) / w.sum()
    return out


def band_fg_amplitudes(afg, edges=E_BANDS):
    """A_fg de chaque bande : A_fg dans la bande 1, puis suit le rapport des spectres E^-2.7 / E^-2.3."""
    r = band_fraction(GAMMA_FG, edges) / band_fraction(GAMMA_EG, edges)
    return afg * r / r[0]


def band_feg(theta, r=1.0):
    """Fraction extragalactique (non résolue) de l'intensité dans chaque bande, dans le masque :
    f_b = (1 - f_iso) r / [(1 - f_iso) r + f_iso + A_fg,b], r = <I_non résolu> / <I_eg total>."""
    return (1 - F_ISO) * r / ((1 - F_ISO) * r + F_ISO + band_fg_amplitudes(float(theta[5])))


# ---------------------------------------------------------------- cartes d'instrument et de ciel
def gal_latlon(nside=NSIDE):
    """Latitude et longitude galactiques de chaque pixel [deg] (cartes en coordonnées galactiques)."""
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    return 90.0 - np.rad2deg(th), np.rad2deg(ph)


def exposure_map(nside=NSIDE, dipole=EXPOSURE_DIPOLE):
    """Exposition relative (moyenne 1), plus forte vers le pôle nord céleste."""
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    th_c, _ = hp.Rotator(coord=["G", "C"])(th, ph)
    expo = 1.0 + dipole * np.cos(th_c)                           # cos(colatitude) = sin(déclinaison)
    return expo / expo.mean()


def foreground_template(nside=NSIDE):
    """Partie lisse et connue de l'avant-plan, normalisée à une moyenne de 1 sur |b| > 30 deg."""
    b, l = gal_latlon(nside)
    t = (1.0 + 0.3 * np.cos(np.deg2rad(l))) / (np.abs(np.sin(np.deg2rad(b))) + 0.15)
    return t / t[np.abs(b) > B_CUT_DEG].mean()


def foreground_map(rng, nside=NSIDE, kind="standard", rel_amp=0.3):
    """Avant-plan d'une réalisation : gabarit x max(0, 1 + 0.3 g), g de spectre en ell^-3 et de variance 1."""
    if kind == "flat":
        return np.ones(hp.nside2npix(nside))
    ell = np.arange(3 * nside)
    cl = np.where(ell >= 2, (np.maximum(ell, 2) / 10.0) ** -3.0, 0.0)
    g = hp.synfast(cl / np.sum((2 * ell + 1) * cl / (4 * np.pi)), nside, lmax=3 * nside - 1)
    fg = foreground_template(nside) * np.clip(1.0 + rel_amp * g, 0.0, None)
    if kind == "bubble":
        b, l = gal_latlon(nside)
        l = (l + 180.0) % 360.0 - 180.0
        for b0 in (35.0, -35.0):
            fg = fg + 1.5 * np.exp(-(l ** 2 + (b - b0) ** 2) / (2 * 12.0 ** 2))
    return fg


# ---------------------------------------------------------------- observation
def observe(flux, mean_flux, theta, rng, fg_kind="standard", beams=None, exposure=None, nside=NSIDE):
    """Comptages de photons des NB bandes.

    flux, mean_flux : carte de flux extragalactique et sa moyenne attendue (sky.GlassSky).
    fg_kind : "standard", "bubble", "bright_ps" ou "flat". Renvoie (counts (NB, npix), photons moyens par pixel)."""
    beams = band_beams(3 * nside - 1) if beams is None else beams
    exposure = exposure_map(nside) if exposure is None else exposure
    afg_b = band_fg_amplitudes(float(theta[5]))
    nbar = band_photons_per_pixel(nside)
    fg = foreground_map(rng, nside, kind=fg_kind if fg_kind in ("bubble", "flat") else "standard")
    eg = (1.0 - F_ISO) * flux / mean_flux
    if fg_kind == "bright_ps":                       # 12 sources ~ 20 x le flux moyen d'un pixel, hors masque
        b, _ = gal_latlon(nside)
        eg = eg.copy()
        eg[rng.choice(np.where(np.abs(b) > B_CUT_DEG + 5)[0], 12, replace=False)] += 15.0 * (nside / 128) ** 2
    counts = np.zeros((NB, eg.size))
    for k in range(NB):
        sky = hp.smoothing(eg + F_ISO + afg_b[k] * fg, beam_window=beams[k], lmax=len(beams[k]) - 1, iter=1)
        counts[k] = rng.poisson(nbar[k] * exposure * np.clip(sky, 0.0, None) / (1.0 + afg_b[k]))
    return counts, nbar
