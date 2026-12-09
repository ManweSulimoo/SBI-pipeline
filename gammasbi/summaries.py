"""
summaries.py -- Le simulateur complet de la SBI : theta -> résumés.

    theta -> GlassSky (CCL + GLASS + sources) -> instrument (Fermi) -> analysis -> résumés

  * "cl"  : les 21 spectres (10 gamma x gamma entre bandes, 8 gamma x galaxies, 3 galaxies),
            16 bandes en ell (ell <= 256) -> (21, 16) ;
  * "pdf" : distribution des pixels de chaque carte gamma lissée à 1 deg, 6 quantiles -> (4, 6) ;
            elle voit les sources brillantes et l'asymétrie que les C_ell ne voient pas ;
  * "aux" : quantités cachées, jamais données au réseau, qui ne dépendent que de theta : biais gamma
            effectif, log10 du terme de Poisson non résolu, fraction de l'intensité dans les sources
            résolues. Elles servent à interpréter le latent.
"""
import numpy as np

from .analysis import Estimator, analysis_masks, galaxy_deltas, gamma_deltas, one_point
from .config import LMAX_USE, N_RESOLVED, NSIDE
from .instrument import NB, band_beams, exposure_map, foreground_template, observe
from .sky import GlassSky, realised_poisson
from .theory import pair_names

PAIR_NAMES = [a + b for a, b, _, _ in pair_names(NB)]
GAMMA_ONLY = [i for i, n in enumerate(PAIR_NAMES) if "G" not in n]
AUX_NAMES = ["b_gamma_eff", "log10_poisson_unres", "resolved_fraction"]


def hidden_quantities(sky):
    s1 = sum((c["nbar"] * c["flux"]).sum() for c in sky.contents)
    sb = sum((c["nbar"] * c["flux"] * c["bias"]).sum() for c in sky.contents)
    sr = sum((c["nbar"] * c["flux"])[c["flux"] > sky.flux_cut].sum() for c in sky.contents)
    return np.array([sb / s1, np.log10(realised_poisson(sky.contents, sky.nside, sky.flux_cut)), sr / s1])


class Forward:
    """Forward()(theta, seed, fg_kind) -> {"cl", "pdf", "aux", "ell"}.
    Garde ce qui ne dépend pas de theta (PSF des bandes, exposition, gabarit, couplage des galaxies)."""

    def __init__(self, nside=NSIDE):
        self.nside = nside
        self.beams = band_beams(3 * nside - 1)
        self.expo = exposure_map(nside)
        self.tmpl = foreground_template(nside)
        self.w_galgal = None

    def __call__(self, theta, seed, fg_kind="standard", return_maps=False):
        rng = np.random.default_rng(seed)
        sky = GlassSky(theta, nside=self.nside, n_resolved=N_RESOLVED)
        sim = sky.simulate(seed=int(rng.integers(2 ** 62)))
        counts, nbar = observe(sim["flux"], sky.mean_flux, theta, rng, fg_kind, self.beams, self.expo, self.nside)
        mask_g, mask_G = analysis_masks(sim["bright_pix"], self.nside)
        dg, ng = gamma_deltas(counts, nbar, self.expo, mask_g, template=self.tmpl, beams=self.beams)
        dG, nG = galaxy_deltas(sim["gal_counts"], mask_G)
        est = Estimator(mask_g, mask_G, self.nside, w_galgal=self.w_galgal)
        self.w_galgal = est.w["GG"]
        bp = est.measure(dg, dG, noise=np.concatenate([ng, nG]))
        keep = est.ell <= LMAX_USE
        out = {"cl": np.array([bp[n][keep] for n in PAIR_NAMES]), "pdf": one_point(dg, mask_g),
               "aux": hidden_quantities(sky), "ell": est.ell[keep]}
        if return_maps:
            out.update(sky=sky, sim=sim, counts=counts, masks=(mask_g, mask_G), deltas=(dg, dG),
                       noise=(ng, nG), estimator=est)
        return out
