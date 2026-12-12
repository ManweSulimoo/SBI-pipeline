"""
analysis.py -- From counts to summaries: masks, delta maps, NaMaster spectra, pixel distribution.

  * masks: |b| > 30 deg; for the gamma maps, in addition, a 1.5 deg disc around each resolved
    source. No holes in the galaxy maps: these sources (nearby massive halos) are in overdense
    regions, masking them would lower the clustering of the galaxies;
  * delta maps: normalised by their mean inside the mask, as on real data; foreground template
    fitted and subtracted (the random part of the foreground remains);
  * photon and galaxy noise: estimated from the counts and removed from the auto-spectra;
  * spectra: NaMaster pseudo-C_ell, inverted coupling matrix, bandpowers of 16 multipoles.
"""
import healpy as hp
import numpy as np
import pymaster as nmt

from .config import APO_DEG, B_CUT_DEG, GALAXIES_PER_SR, NLB, NSIDE, PDF_FWHM_DEG, PDF_QUANTILES, SRC_MASK_DEG
from .instrument import gal_latlon
from .theory import pair_names


def analysis_masks(bright_pix, nside=NSIDE, radius_deg=SRC_MASK_DEG, apo_deg=APO_DEG):
    """(gamma mask, galaxy mask), apodised (NaMaster C1).

    Both keep |b| > B_CUT_DEG; the gamma mask also has a hole around each resolved source.

    Args:
        bright_pix (np.ndarray): pixels of the resolved sources (repeats allowed).
        nside (int): HEALPix resolution.
        radius_deg (float): radius of the hole around each resolved source [deg].
        apo_deg (float): apodisation scale [deg].

    Returns:
        tuple: (gamma mask, galaxy mask), two arrays (npix,) between 0 and 1.
    """
    b, _ = gal_latlon(nside)
    gal = (np.abs(b) > B_CUT_DEG).astype(float)
    gam = gal.copy()
    for v in np.array(hp.pix2vec(nside, np.unique(bright_pix))).T:
        gam[hp.query_disc(nside, v, np.deg2rad(radius_deg))] = 0.0
    return nmt.mask_apodization(gam, apo_deg, apotype="C1"), nmt.mask_apodization(gal, apo_deg, apotype="C1")


def gamma_deltas(counts, nbar, exposure, mask, template=None, beams=None):
    """Delta maps of the bands and level of their (flat) photon noise.
    delta = (N / (nbar expo)) / mean - 1; noise = pix_area <w^2 N / (nbar expo mean)^2> / <w^2>.

    With a template, the template smoothed by the PSF of the band is fitted inside the mask and subtracted.

    Args:
        counts (np.ndarray): photon counts, shape (NB, npix).
        nbar (np.ndarray): mean photons per pixel of each band, shape (NB,).
        exposure (np.ndarray): relative exposure, shape (npix,).
        mask (np.ndarray): apodised gamma mask, shape (npix,).
        template (np.ndarray or None): foreground template (npix,) to fit and subtract; None: no fit.
        beams (np.ndarray or None): B_ell of the bands, shape (NB, lmax + 1); needed with a template.

    Returns:
        tuple: (deltas, noise): the delta maps (NB, npix) and their noise levels (NB,) [sr].
    """
    w2 = mask ** 2
    pix = hp.nside2pixarea(hp.npix2nside(counts.shape[1]))
    deltas, noise = np.zeros_like(counts), np.zeros(len(counts))
    for k in range(len(counts)):
        rate = counts[k] / (nbar[k] * exposure)
        mean = np.sum(mask * rate) / np.sum(mask)
        d = rate / mean - 1.0
        if template is not None:
            t = hp.smoothing(template, beam_window=beams[k], iter=1)
            t = t - np.sum(mask * t) / np.sum(mask)
            d = d - np.sum(w2 * d * t) / np.sum(w2 * t * t) * t
        deltas[k] = d
        noise[k] = pix * np.sum(w2 * counts[k] / (nbar[k] * exposure * mean) ** 2) / np.sum(w2)
    return deltas, noise


def galaxy_deltas(gal_counts, mask):
    """Delta maps of the galaxy bins and level of their shot noise.

    Args:
        gal_counts (np.ndarray): galaxy counts, shape (n_bins, npix).
        mask (np.ndarray): apodised galaxy mask, shape (npix,).

    Returns:
        tuple: (deltas, noise): N / n_gal - 1 for each bin (n_bins, npix) and the shot-noise levels (n_bins,) [sr].
    """
    nside = hp.npix2nside(gal_counts.shape[1])
    ngal = GALAXIES_PER_SR * hp.nside2pixarea(nside)
    w2 = mask ** 2
    noise = hp.nside2pixarea(nside) * (w2 * gal_counts / ngal ** 2).sum(1) / w2.sum()
    return gal_counts / ngal - 1.0, noise


def one_point(deltas, mask, fwhm_deg=PDF_FWHM_DEG, q=PDF_QUANTILES):
    """Quantiles of the pixel distribution of each smoothed gamma map (masked pixels set to 0
    before smoothing, so that the masked sources do not leak out).

    Args:
        deltas (np.ndarray): gamma delta maps, shape (NB, npix).
        mask (np.ndarray): apodised gamma mask, shape (npix,); the quantiles use the pixels where mask > 0.9.
        fwhm_deg (float): FWHM of the Gaussian smoothing [deg].
        q (np.ndarray): quantile levels.

    Returns:
        np.ndarray: the quantiles, shape (NB, len(q)).
    """
    inside = mask > 0.9
    return np.array([np.quantile(hp.smoothing(np.where(mask > 0.5, d, 0.0), fwhm=np.deg2rad(fwhm_deg), iter=1)[inside], q)
                     for d in deltas])


def _workspace(m1, m2, bins):
    """NaMaster coupling matrix (NmtWorkspace) of two masks, for spin-0 fields and the bands bins."""
    f1, f2 = nmt.NmtField(m1, [np.zeros_like(m1)]), nmt.NmtField(m2, [np.zeros_like(m2)])
    if hasattr(nmt.NmtWorkspace, "from_fields"):             # NaMaster >= 2
        return nmt.NmtWorkspace.from_fields(f1, f2, bins)
    w = nmt.NmtWorkspace()
    w.compute_coupling_matrix(f1, f2, bins)
    return w


class Estimator:
    """NaMaster spectra of all the pairs. One coupling matrix per pair of masks:
    gamma x gamma and gamma x galaxies change with each realisation (the holes follow the sources),
    galaxies x galaxies is fixed (w_galgal, reusable).

    Attributes:
        masks (dict): {"g": gamma mask, "G": galaxy mask}, arrays (npix,).
        bins (pymaster.NmtBin): linear bands of nlb multipoles.
        ell (np.ndarray): effective multipole of each band, shape (n_bands,).
        w (dict): coupling matrices (pymaster.NmtWorkspace) of the mask pairs "gg", "gG" and "GG".
    """

    def __init__(self, mask_gamma, mask_gal, nside=NSIDE, nlb=NLB, w_galgal=None):
        """Computes the coupling matrices of the masks.

        Args:
            mask_gamma (np.ndarray): apodised gamma mask, shape (npix,).
            mask_gal (np.ndarray): apodised galaxy mask, shape (npix,).
            nside (int): HEALPix resolution.
            nlb (int): width of the multipole bands.
            w_galgal (pymaster.NmtWorkspace or None): galaxy x galaxy coupling matrix of a previous
                Estimator, reused because the galaxy mask does not change; None: computed.
        """
        self.masks = {"g": mask_gamma, "G": mask_gal}
        self.nside = nside
        self.bins = nmt.NmtBin.from_nside_linear(nside, nlb)
        self.ell = self.bins.get_effective_ells()
        self.w = {"gg": _workspace(mask_gamma, mask_gamma, self.bins),
                  "gG": _workspace(mask_gamma, mask_gal, self.bins),
                  "GG": w_galgal if w_galgal is not None else _workspace(mask_gal, mask_gal, self.bins)}

    def measure(self, gamma_maps, gal_maps, noise=None):
        """Decoupled bandpowers of all the pairs of maps.

        Args:
            gamma_maps (np.ndarray): gamma delta maps, shape (NB, npix).
            gal_maps (np.ndarray): galaxy delta maps, shape (n_bins, npix).
            noise (np.ndarray or None): flat noise levels [sr], gamma bands then galaxies, removed from
                the auto-spectra; None: nothing removed.

        Returns:
            dict: {"g0g1": bandpowers, ...} for all the pairs (theory.pair_names), arrays (n_bands,).
        """
        maps = list(gamma_maps) + list(gal_maps)
        fields = [nmt.NmtField(self.masks["g" if i < len(gamma_maps) else "G"], [m]) for i, m in enumerate(maps)]
        out = {}
        for a, b, i, j in pair_names(len(gamma_maps)):
            cl = nmt.compute_coupled_cell(fields[i], fields[j])
            if noise is not None and i == j:
                cl = cl - noise[i] * np.mean(self.masks[a[0]] ** 2)
            out[a + b] = self.w[a[0] + b[0]].decouple_cell(cl)[0]
        return out

    def bin_theory(self, name, cl):
        """What the estimator returns on average for the true spectrum cl of the pair name.

        Args:
            name (str): name of the pair, e.g. "g0G1".
            cl (np.ndarray): true spectrum for ell = 0..3 nside - 1 (a longer array is cut).

        Returns:
            np.ndarray: binned prediction, shape (n_bands,), to compare with measure().
        """
        w = self.w[name[0] + ("G" if "G" in name[1:] else "g")]
        return w.decouple_cell(w.couple_cell([np.asarray(cl)[: 3 * self.nside]]))[0]
