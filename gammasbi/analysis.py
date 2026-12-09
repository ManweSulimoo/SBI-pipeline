"""
analysis.py -- Des comptages aux résumés : masques, cartes delta, spectres NaMaster, distribution des pixels.

  * masques : |b| > 30 deg ; pour les cartes gamma, en plus, un disque de 1.5 deg autour de chaque
    source résolue. Pas de trous dans les cartes de galaxies : ces sources (halos massifs proches)
    sont dans des régions surdenses, les masquer baisserait l'agrégation des galaxies ;
  * cartes delta : normalisées par leur moyenne dans le masque, comme sur des données ; gabarit
    d'avant-plan ajusté et soustrait (la partie aléatoire de l'avant-plan reste) ;
  * bruit de photons et de galaxies : estimé sur les comptages et retiré des auto-spectres ;
  * spectres : pseudo-C_ell NaMaster, matrice de couplage inversée, bandes de 16 multipôles.
"""
import healpy as hp
import numpy as np
import pymaster as nmt

from .config import APO_DEG, B_CUT_DEG, GALAXIES_PER_SR, NLB, NSIDE, PDF_FWHM_DEG, PDF_QUANTILES, SRC_MASK_DEG
from .instrument import gal_latlon
from .theory import pair_names


def analysis_masks(bright_pix, nside=NSIDE, radius_deg=SRC_MASK_DEG, apo_deg=APO_DEG):
    """(masque gamma, masque galaxies), apodisés (NaMaster C1)."""
    b, _ = gal_latlon(nside)
    gal = (np.abs(b) > B_CUT_DEG).astype(float)
    gam = gal.copy()
    for v in np.array(hp.pix2vec(nside, np.unique(bright_pix))).T:
        gam[hp.query_disc(nside, v, np.deg2rad(radius_deg))] = 0.0
    return nmt.mask_apodization(gam, apo_deg, apotype="C1"), nmt.mask_apodization(gal, apo_deg, apotype="C1")


def gamma_deltas(counts, nbar, exposure, mask, template=None, beams=None):
    """Cartes delta des bandes et niveau de leur bruit de photons (plat).
    delta = (N / (nbar expo)) / moyenne - 1 ; bruit = aire_pix <w^2 N / (nbar expo moyenne)^2> / <w^2>."""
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
    """Cartes delta des bins de galaxies et niveau de leur bruit de grenaille."""
    nside = hp.npix2nside(gal_counts.shape[1])
    ngal = GALAXIES_PER_SR * hp.nside2pixarea(nside)
    w2 = mask ** 2
    noise = hp.nside2pixarea(nside) * (w2 * gal_counts / ngal ** 2).sum(1) / w2.sum()
    return gal_counts / ngal - 1.0, noise


def one_point(deltas, mask, fwhm_deg=PDF_FWHM_DEG, q=PDF_QUANTILES):
    """Quantiles de la distribution des pixels de chaque carte gamma lissée (pixels masqués mis à 0
    avant lissage, pour que les sources masquées ne débordent pas)."""
    inside = mask > 0.9
    return np.array([np.quantile(hp.smoothing(np.where(mask > 0.5, d, 0.0), fwhm=np.deg2rad(fwhm_deg), iter=1)[inside], q)
                     for d in deltas])


def _workspace(m1, m2, bins):
    f1, f2 = nmt.NmtField(m1, [np.zeros_like(m1)]), nmt.NmtField(m2, [np.zeros_like(m2)])
    if hasattr(nmt.NmtWorkspace, "from_fields"):             # NaMaster >= 2
        return nmt.NmtWorkspace.from_fields(f1, f2, bins)
    w = nmt.NmtWorkspace()
    w.compute_coupling_matrix(f1, f2, bins)
    return w


class Estimator:
    """Spectres NaMaster de toutes les paires. Une matrice de couplage par couple de masques :
    gamma x gamma et gamma x galaxies changent à chaque réalisation (les trous suivent les sources),
    galaxies x galaxies est fixe (w_galgal, réutilisable)."""

    def __init__(self, mask_gamma, mask_gal, nside=NSIDE, nlb=NLB, w_galgal=None):
        self.masks = {"g": mask_gamma, "G": mask_gal}
        self.nside = nside
        self.bins = nmt.NmtBin.from_nside_linear(nside, nlb)
        self.ell = self.bins.get_effective_ells()
        self.w = {"gg": _workspace(mask_gamma, mask_gamma, self.bins),
                  "gG": _workspace(mask_gamma, mask_gal, self.bins),
                  "GG": w_galgal if w_galgal is not None else _workspace(mask_gal, mask_gal, self.bins)}

    def measure(self, gamma_maps, gal_maps, noise=None):
        """{"g0g1": bandpowers, ...} ; noise : niveaux de bruit plat (bandes gamma puis galaxies)
        retirés des auto-spectres."""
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
        """Ce que l'estimateur rend en moyenne pour le spectre vrai cl (ell = 0..3 nside - 1) de la paire name."""
        w = self.w[name[0] + ("G" if "G" in name[1:] else "g")]
        return w.decouple_cell(w.couple_cell([np.asarray(cl)[: 3 * self.nside]]))[0]
