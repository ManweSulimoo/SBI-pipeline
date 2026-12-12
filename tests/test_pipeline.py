"""
Consistency tests of the pipeline (pytest tests/, ~1 min). They check that each step does what it
claims, by comparing it with an independent prediction:
  * instrument: bands and PSF correctly normalised;
  * theory: 21 finite spectra, positive auto-spectra;
  * grids of the simulator: realised Poisson term = continuous calculation (to 2 %);
  * simulator: simulated spectra = theory on its own shells (to 5 %, 4 realisations);
    theory on the shells = continuous mu(theta) for the galaxies (to 3 %);
  * full simulator: summaries of the right shape, finite, and reproducible (same seed, same summaries).
"""
import os
import sys
import warnings

import healpy as hp
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
warnings.filterwarnings("ignore")

from gammasbi.config import GALAXIES_PER_SR, N_RESOLVED, THETA_FID     # noqa: E402
from gammasbi.cosmo import make_cosmo                                  # noqa: E402
from gammasbi.instrument import NB, band_beams, band_fraction         # noqa: E402
from gammasbi.sky import GlassSky, realised_poisson                    # noqa: E402
from gammasbi.theory import gamma_kernel, theory_cls                   # noqa: E402


@pytest.fixture(scope="module")
def cosmo():
    """Cosmology of the fiducial point, shared by the tests of the module."""
    return make_cosmo(THETA_FID[0], THETA_FID[1])


@pytest.fixture(scope="module")
def sky(cosmo):
    """GlassSky of the fiducial point, with N_RESOLVED resolved sources."""
    return GlassSky(THETA_FID, cosmo=cosmo, n_resolved=N_RESOLVED)


def test_instrument():
    """Band fractions sum to 1; B_ell = 1 at ell = 0, and the PSF narrows with energy."""
    assert np.isclose(band_fraction(2.3).sum(), 1.0)
    b = band_beams()
    assert b.shape[0] == NB and np.allclose(b[:, 0], 1.0) and np.all(np.diff(b[:, 200]) > 0)   # narrower PSF at high energy


def test_theory(cosmo, sky):
    """theory_cls gives 21 finite spectra with positive auto-spectra, and 0.9 < r < 1."""
    th, info = theory_cls(THETA_FID, flux_cut=sky.flux_cut, cosmo=cosmo)
    assert len(th) == NB * (NB + 1) // 2 + NB * 2 + 3
    assert all(np.all(np.isfinite(c)) for c in th.values())
    assert all(np.all(th[k][2:] > 0) for k in th if k[:2] == k[2:])
    assert 0.9 < info["r"] < 1.0


@pytest.mark.parametrize("cut", [False, True])
def test_poisson_grid(cosmo, sky, cut):
    """Poisson term realised by the sub-shells = continuous calculation (to 2 %), with and without flux cut."""
    fc = sky.flux_cut if cut else None
    p_cont = gamma_kernel(cosmo, THETA_FID[2], THETA_FID[3], flux_cut=fc)[3]
    assert abs(realised_poisson(sky.contents, sky.nside, fc) / p_cont - 1) < 0.02


def test_sky_vs_discrete_theory(sky):
    """Spectra of 4 simulated skies = discrete_theory (to 5 % over 20 <= ell < 250)."""
    th = sky.discrete_theory()
    acc = {}
    for seed in range(4):
        s = sky.simulate(seed)
        maps = [s["flux"] / sky.mean_flux - 1] + list(s["gal_counts"] / sky.ngal - 1)
        alms = [hp.map2alm(m, iter=1) for m in maps]
        names = ["eg", "G1", "G2"]
        for i in range(3):
            for j in range(i, 3):
                acc.setdefault(names[i] + names[j], []).append(hp.alm2cl(alms[i], alms[j]))
    for k in ["egeg", "egG1", "G1G1", "G2G2"]:
        m = np.mean(acc[k], 0)
        assert abs(m[20:250].sum() / th[k][20:250].sum() - 1) < 0.05, k


def test_discrete_vs_continuous(cosmo, sky):
    """Galaxy spectra on the shells (shot noise removed) = continuous theory_cls (to 3 %)."""
    th, _ = theory_cls(THETA_FID, flux_cut=sky.flux_cut, cosmo=cosmo)
    d = sky.discrete_theory()
    for k in ["G1G1", "G2G2"]:
        ratio = (d[k][20:250] - 1 / GALAXIES_PER_SR).sum() / th[k][20:250].sum()
        assert abs(ratio - 1) < 0.03, (k, ratio)


def test_forward():
    """Forward gives summaries of the right shapes, all finite."""
    from gammasbi.summaries import Forward
    out = Forward()(THETA_FID, seed=0)
    assert out["cl"].shape == (21, 16) and out["pdf"].shape == (4, 6) and out["aux"].shape == (3,)
    assert np.all(np.isfinite(out["cl"])) and np.all(np.isfinite(out["pdf"]))


def test_forward_reproducible():
    """All the randomness comes from the seed, galactic foreground included."""
    from gammasbi.summaries import Forward
    fwd = Forward()
    a, b = fwd(THETA_FID, seed=0), fwd(THETA_FID, seed=0)
    assert all(np.array_equal(a[k], b[k]) for k in ["cl", "pdf", "aux"])
