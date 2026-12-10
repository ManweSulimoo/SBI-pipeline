"""
summaries.py -- The full simulator of the SBI: theta -> summaries.

    theta -> GlassSky (CCL + GLASS + sources) -> instrument (Fermi) -> analysis -> summaries

  * "cl"  : the 21 spectra (10 gamma x gamma between bands, 8 gamma x galaxies, 3 galaxies),
            16 bands in ell (ell <= 256) -> (21, 16);
  * "pdf" : pixel distribution of each gamma map smoothed at 1 deg, 6 quantiles -> (4, 6);
            it sees the bright sources and the asymmetry that the C_ell do not see;
  * "aux" : hidden quantities, never given to the network, that depend only on theta: effective
            gamma bias, log10 of the unresolved Poisson term, fraction of the intensity in the resolved
            sources. They are used to interpret the latent space.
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
    Keeps what does not depend on theta (PSF of the bands, exposure, template, galaxy coupling)."""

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
