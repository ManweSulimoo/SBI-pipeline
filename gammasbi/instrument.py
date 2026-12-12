"""
instrument.py -- What Fermi-LAT sees of the simulated sky: energy bands, PSF, exposure,
galactic foreground, photons.

    sky_b     = (1 - f_iso) I_eg / <I_eg> + f_iso + A_fg,b x foreground
    photons_b ~ Poisson( n_b x exposure x [sky_b smoothed by the PSF of the band] / (1 + A_fg,b) )

  * bands 1-2.5-6-15-100 GeV; the photons follow E^-2.3 (70 % in the first band, 3 % in the
    last one). The PSF shrinks with energy: the high energies see the small scales,
    with few photons;
  * PSF: theta_68(E) = [ (5 deg (E / 100 MeV)^-0.8)^2 + (0.1 deg)^2 ]^1/2, Gaussian shape,
    averaged over the energies of the band. Approximation of the Pass 8 IRFs (King functions in reality);
  * exposure: 1 + 0.15 sin(declination) (approximation of the gtexpcube2 map);
  * foreground: template smooth in latitude (known) x (1 + 0.3 g), g a Gaussian field in ell^-3 (unknown),
    amplitude A_fg in band 1 and spectrum E^-2.7 (approximation of the gll_iem model).
    Out-of-model variants for the misspecification tests: "bubble" (two lobes above
    and below the galactic centre), "bright_ps" (12 bright sources missed by the mask);
    "flat" (uniform foreground: same dilution, no structure) for diagnostics.
"""
import healpy as hp
import numpy as np

from .config import B_CUT_DEG, E_BANDS, EXPOSURE_DIPOLE, F_ISO, GAMMA_EG, GAMMA_FG, LMAX, NSIDE, PHOTONS_PER_SR

NB = len(E_BANDS) - 1


# ---------------------------------------------------------------- energy bands and PSF
def theta68_deg(e_gev):
    """Radius containing 68 % of the photons of a point source [deg] (Pass 8 approximation)."""
    return np.hypot(5.0 * (np.asarray(e_gev) / 0.1) ** -0.8, 0.1)


def band_fraction(index, edges=E_BANDS):
    """Fraction of the photons of an E^-index spectrum in each band."""
    f = edges[:-1] ** (1 - index) - edges[1:] ** (1 - index)
    return f / (edges[0] ** (1 - index) - edges[-1] ** (1 - index))


def band_photons_per_pixel(nside=NSIDE):
    """Mean number of photons per pixel in each band (array (NB,)), for a spectrum E^-GAMMA_EG."""
    return PHOTONS_PER_SR * hp.nside2pixarea(nside) * band_fraction(GAMMA_EG)


def band_beams(lmax=LMAX, edges=E_BANDS, index=GAMMA_EG, n_e=50):
    """B_ell of each band: Gaussian beam of theta_68(E) averaged over the band, weighted by the
    number of photons.

    Args:
        lmax (int): largest multipole.
        edges (np.ndarray): band edges [GeV], shape (NB + 1,).
        index (float): photon index of the spectrum E^-index used as the weight.
        n_e (int): number of energies per band for the average.

    Returns:
        np.ndarray: B_ell of each band, shape (NB, lmax + 1), equal to 1 at ell = 0.
    """
    ell = np.arange(lmax + 1)
    out = np.zeros((len(edges) - 1, lmax + 1))
    for b, (e0, e1) in enumerate(zip(edges[:-1], edges[1:])):
        e = np.geomspace(e0, e1, n_e)
        w = e ** (1 - index)                                    # dN/dlnE
        sigma = np.deg2rad(theta68_deg(e)) / 1.515              # 2D Gaussian: theta_68 = 1.515 sigma
        out[b] = (w[:, None] * np.exp(-0.5 * np.outer(sigma ** 2, ell * (ell + 1)))).sum(0) / w.sum()
    return out


def band_fg_amplitudes(afg, edges=E_BANDS):
    """A_fg of each band: A_fg in band 1, then follows the ratio of the spectra E^-2.7 / E^-2.3."""
    r = band_fraction(GAMMA_FG, edges) / band_fraction(GAMMA_EG, edges)
    return afg * r / r[0]


def band_feg(theta, r=1.0):
    """Extragalactic (unresolved) fraction of the intensity in each band, inside the mask:
    f_b = (1 - f_iso) r / [(1 - f_iso) r + f_iso + A_fg,b], r = <I_unresolved> / <I_eg total>."""
    return (1 - F_ISO) * r / ((1 - F_ISO) * r + F_ISO + band_fg_amplitudes(float(theta[5])))


# ---------------------------------------------------------------- instrument and sky maps
def gal_latlon(nside=NSIDE):
    """Galactic latitude and longitude of each pixel [deg] (maps in galactic coordinates)."""
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    return 90.0 - np.rad2deg(th), np.rad2deg(ph)


def exposure_map(nside=NSIDE, dipole=EXPOSURE_DIPOLE):
    """Relative exposure (mean 1), higher towards the north celestial pole."""
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    th_c, _ = hp.Rotator(coord=["G", "C"])(th, ph)
    expo = 1.0 + dipole * np.cos(th_c)                           # cos(colatitude) = sin(declination)
    return expo / expo.mean()


def foreground_template(nside=NSIDE):
    """Smooth and known part of the foreground, normalised to a mean of 1 over |b| > 30 deg."""
    b, l = gal_latlon(nside)
    t = (1.0 + 0.3 * np.cos(np.deg2rad(l))) / (np.abs(np.sin(np.deg2rad(b))) + 0.15)
    return t / t[np.abs(b) > B_CUT_DEG].mean()


def gaussian_map(cl, nside, rng):
    """Gaussian map of spectrum cl, drawn with rng. Same algorithm as hp.synfast (a_lm real for m = 0,
    complex for m > 0), which would draw from numpy's global generator, outside the seed of the simulation.

    Args:
        cl (np.ndarray): angular power spectrum for ell = 0..lmax.
        nside (int): HEALPix resolution of the map.
        rng (np.random.Generator): random generator of the simulation.

    Returns:
        np.ndarray: the map, shape (npix,).
    """
    lmax = len(cl) - 1
    ell, m = hp.Alm.getlm(lmax)
    alm = (rng.standard_normal(ell.size) + 1j * rng.standard_normal(ell.size)) * np.sqrt(cl[ell] / 2)
    alm[m == 0] = alm[m == 0].real * np.sqrt(2)
    return hp.alm2map(alm, nside, lmax=lmax)


def foreground_map(rng, nside=NSIDE, kind="standard", rel_amp=0.3):
    """Foreground of one realisation: template x max(0, 1 + 0.3 g), g with an ell^-3 spectrum and unit
    variance, drawn with rng.

    Args:
        rng (np.random.Generator): random generator of the simulation.
        nside (int): HEALPix resolution.
        kind (str): "standard"; "bubble" (two lobes added above and below the galactic centre);
            "flat" (uniform map of ones, nothing drawn).
        rel_amp (float): relative amplitude of the random part (the 0.3 above).

    Returns:
        np.ndarray: the foreground map, shape (npix,).
    """
    if kind == "flat":
        return np.ones(hp.nside2npix(nside))
    ell = np.arange(3 * nside)
    cl = np.where(ell >= 2, (np.maximum(ell, 2) / 10.0) ** -3.0, 0.0)
    g = gaussian_map(cl / np.sum((2 * ell + 1) * cl / (4 * np.pi)), nside, rng)
    fg = foreground_template(nside) * np.clip(1.0 + rel_amp * g, 0.0, None)
    if kind == "bubble":
        b, l = gal_latlon(nside)
        l = (l + 180.0) % 360.0 - 180.0
        for b0 in (35.0, -35.0):
            fg = fg + 1.5 * np.exp(-(l ** 2 + (b - b0) ** 2) / (2 * 12.0 ** 2))
    return fg


# ---------------------------------------------------------------- observation
def observe(flux, mean_flux, theta, rng, fg_kind="standard", beams=None, exposure=None, nside=NSIDE):
    """Photon counts of the NB bands.

    Args:
        flux (np.ndarray): extragalactic flux map (sky.GlassSky.simulate), shape (npix,).
        mean_flux (float): its expected mean (sky.GlassSky.mean_flux).
        theta (array-like): the 6 parameters; only A_fg (theta[5]) is used here.
        rng (np.random.Generator): random generator of the simulation (foreground and photons).
        fg_kind (str): "standard", "bubble", "bright_ps" or "flat".
        beams (np.ndarray or None): B_ell of the bands, shape (NB, lmax + 1); None: band_beams(3 nside - 1).
        exposure (np.ndarray or None): relative exposure, shape (npix,); None: exposure_map(nside).
        nside (int): HEALPix resolution.

    Returns:
        tuple: (counts, nbar): photon counts (NB, npix) and mean photons per pixel of each band (NB,).
    """
    beams = band_beams(3 * nside - 1) if beams is None else beams
    exposure = exposure_map(nside) if exposure is None else exposure
    afg_b = band_fg_amplitudes(float(theta[5]))
    nbar = band_photons_per_pixel(nside)
    fg = foreground_map(rng, nside, kind=fg_kind if fg_kind in ("bubble", "flat") else "standard")
    eg = (1.0 - F_ISO) * flux / mean_flux
    if fg_kind == "bright_ps":                       # 12 sources ~ 20 x the mean flux of a pixel, outside the mask
        b, _ = gal_latlon(nside)
        eg = eg.copy()
        eg[rng.choice(np.where(np.abs(b) > B_CUT_DEG + 5)[0], 12, replace=False)] += 15.0 * (nside / 128) ** 2
    counts = np.zeros((NB, eg.size))
    for k in range(NB):
        sky = hp.smoothing(eg + F_ISO + afg_b[k] * fg, beam_window=beams[k], lmax=len(beams[k]) - 1, iter=1)
        counts[k] = rng.poisson(nbar[k] * exposure * np.clip(sky, 0.0, None) / (1.0 + afg_b[k]))
    return counts, nbar
