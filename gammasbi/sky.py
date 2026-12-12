"""
sky.py -- The extragalactic sky simulated with GLASS: lognormal shells and discrete sources.

Two redshift grids between z = 0.05 and 1.35:
  * MATTER shells (~200 Mpc/h, 13 shells, one edge at the boundary between the galaxy bins):
    in each one, two correlated lognormal fields drawn by GLASS, one for the emitting halos
    (bias b_gamma,k, mean of b(M) weighted by the flux) and one for the galaxies (bias b_g),
    with spectra b^2 C_k, b_g^2 C_k and b_gamma,k b_g C_k (C_k: matter C_ell of the shell,
    CCL, Limber). Always > -1 by construction: no linear bias 1 + b delta to truncate
    (which would distort the clustering of the massive halos, b ~ 3 to 6). Thinner, the shells
    would be too contrasted near us for a linear bias to make sense;
  * FLUX sub-shells (10 % of the distance each, 42 sub-shells): they set the distance,
    hence the flux, of each halo. The Poisson term is dominated by the nearby sources, whose
    flux varies quickly with distance: thin sub-shells are needed near us.

In each sub-shell and each pixel: for each mass M > M_min, an integer number of halos
N ~ Poisson(n(M) dV (1 + delta_gamma)), each with flux F(M, z); and N_gal ~ Poisson(n_g dV (1 + delta_g)).
The Poisson term of the sources appears by itself, with its true amplitude.
"""
import glass
import healpy as hp
import numpy as np
import pyccl as ccl

from .config import (FLUX_DLNCHI, GAL_BIN_EDGES, GALAXIES_PER_SR, LMAX, LOG10M, MATTER_DCHI, NSIDE, RARE,
                     Z_MAX, Z_MIN)
from .cosmo import comoving_distance, dvdz, make_cosmo
from .halos import mass_function_and_bias
from .theory import N_GAL_BINS, galaxy_dndz


# ---------------------------------------------------------------- redshift grids
def shell_edges(matter_dchi=MATTER_DCHI, flux_dlnchi=FLUX_DLNCHI, cosmo_ref=None):
    """Redshift edges of the matter shells and of the flux sub-shells (the former are among
    the latter). Placed with a reference cosmology: a computation grid, not a parameter."""
    cosmo_ref = make_cosmo(0.3, 0.8) if cosmo_ref is None else cosmo_ref
    zg = np.linspace(Z_MIN, Z_MAX, 4000)
    chi = comoving_distance(cosmo_ref, zg)
    chi_nodes = np.interp(GAL_BIN_EDGES, zg, chi)
    chi_edges = [chi_nodes[0]]
    for c0, c1 in zip(chi_nodes[:-1], chi_nodes[1:]):
        n = max(int(round((c1 - c0) / matter_dchi)), 1)
        chi_edges.extend(np.linspace(c0, c1, n + 1)[1:])
    z_matter = np.interp(chi_edges, chi, zg)
    n_f = int(np.ceil(np.log(chi[-1] / chi[0]) / flux_dlnchi))
    z_flux = np.interp(np.exp(np.linspace(np.log(chi[0]), np.log(chi[-1]), n_f + 1)), chi, zg)
    return z_matter, np.unique(np.round(np.concatenate([z_flux, z_matter]), 6))


def make_shells(edges, nz=40):
    """One top-hat GLASS window (uniform weight in z) per shell."""
    return [glass.RadialWindow(np.linspace(z0, z1, nz), np.ones(nz), 0.5 * (z0 + z1))
            for z0, z1 in zip(edges[:-1], edges[1:])]


def shell_matter_cls(cosmo, shells, lmax=LMAX):
    """Matter C_ell of each shell (CCL, Limber), ell = 0..lmax; ell = 0, 1 extended by C_2
    (the lognormal transformation needs them; 0 would impose a negative Gaussian dipole)."""
    ell = np.arange(2, lmax + 1)
    out = []
    for sh in shells:
        tr = ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(sh.za, sh.wa), bias=(sh.za, np.ones_like(sh.za)))
        cl = ccl.angular_cl(cosmo, tr, tr, ell)
        out.append(np.concatenate([[cl[0], cl[0]], cl]))
    return out


def tracer_cls(cls_m, b_gamma, b_gal):
    """Spectra of the fields (gamma_0, gal_0, gamma_1, gal_1, ...) in the GLASS order of the pairs
    (i, i), (i, i-1), ..., (i, 0); zero between different shells (disjoint, Limber)."""
    nk = len(cls_m)
    amp = np.ravel(np.column_stack([b_gamma, np.full(nk, b_gal)]))
    cls = []
    for i in range(2 * nk):
        for j in range(i, -1, -1):
            cls.append(amp[i] * amp[j] * cls_m[i // 2] if i // 2 == j // 2 else np.zeros_like(cls_m[0]))
    return cls


# ---------------------------------------------------------------- contents of the sub-shells
def subshell_contents(cosmo, z_flux, lmmin, alpha, nside=NSIDE, model="tinker"):
    """Per sub-shell: mean emitting halos per pixel and per mass, bias, flux, and fraction of the
    galaxies of each bin that lie in it.

    Args:
        cosmo (pyccl.Cosmology): cosmology.
        z_flux (np.ndarray): redshift edges of the flux sub-shells.
        lmmin (float): log10 of M_min [Msun/h], the lightest emitting halo.
        alpha (float): slope of the luminosity-mass relation L = (M / M_min)^alpha.
        nside (int): HEALPix resolution.
        model (str): halo mass function and bias, "tinker" or "sheth99".

    Returns:
        list: one dict per sub-shell: "zc" (central redshift); "nbar" (mean number of halos per pixel),
        "bias" and "flux" (code units), arrays over the emitting masses of LOG10M; "gal_frac" (fraction of
        each galaxy bin, (N_GAL_BINS,)).
    """
    pix = hp.nside2pixarea(nside)
    emit = LOG10M >= lmmin
    dlog = LOG10M[1] - LOG10M[0]
    lum = 10 ** (alpha * (LOG10M[emit] - lmmin))
    out = []
    for z0, z1 in zip(z_flux[:-1], z_flux[1:]):
        z = np.linspace(z0, z1, 40)
        zc = 0.5 * (z0 + z1)
        dn, b = mass_function_and_bias(cosmo, LOG10M[emit], zc, model)
        chic = float(comoving_distance(cosmo, zc))
        out.append({"zc": zc, "nbar": dn * dlog * np.trapezoid(dvdz(cosmo, z), z) * pix, "bias": b,
                    "flux": lum / (chic * (1 + zc)) ** 2,
                    "gal_frac": np.array([np.trapezoid(galaxy_dndz(z, j), z) for j in range(N_GAL_BINS)])})
    return out


def realised_poisson(contents, nside=NSIDE, flux_cut=None):
    """Poisson term of the sources realised by the sub-shells [sr] (F <= flux_cut if given).

    Args:
        contents (list): contents of the sub-shells (subshell_contents).
        nside (int): HEALPix resolution.
        flux_cut (float or None): only the sources with F <= flux_cut count; None: all of them.

    Returns:
        float: the Poisson term [sr], flat in ell.
    """
    keep = (lambda c: c["flux"] <= flux_cut) if flux_cut is not None else (lambda c: slice(None))
    s1 = sum((c["nbar"] * c["flux"])[keep(c)].sum() for c in contents)
    s2 = sum((c["nbar"] * c["flux"] ** 2)[keep(c)].sum() for c in contents)
    return s2 / s1 ** 2 * hp.nside2pixarea(nside)


def resolved_flux_cut(contents, n_resolved, nside=NSIDE):
    """Flux threshold above which there are n_resolved halos on average over the sky: the
    "detected" sources (the equivalent of the 4FGL catalogue), which will be masked."""
    nb = np.concatenate([c["nbar"] for c in contents]) * hp.nside2npix(nside)
    fl = np.concatenate([c["flux"] for c in contents])
    order = np.argsort(fl)[::-1]
    i = np.searchsorted(np.cumsum(nb[order]), n_resolved)
    return fl[order][min(i, len(fl) - 1)]


# ---------------------------------------------------------------- simulation
class GlassSky:
    """Prepares what depends only on theta (grids, GLASS spectra, contents of the shells),
    then simulates as many realisations as wanted (GlassSky(theta).simulate(seed)).

    Attributes:
        theta (np.ndarray): the parameters, shape (6,).
        cosmo (pyccl.Cosmology): cosmology.
        z_matter (np.ndarray): redshift edges of the matter shells.
        z_flux (np.ndarray): redshift edges of the flux sub-shells.
        cls_m (list): matter C_ell of each shell, pixel window included.
        contents (list): contents of the sub-shells (subshell_contents).
        b_gamma (np.ndarray): flux-weighted bias of the emitting halos in each matter shell.
        mean_flux (float): mean extragalactic flux per pixel (code units).
        flux_cut (float or None): flux above which a source is resolved (and masked); None without n_resolved.
        ngal (float): mean number of galaxies per pixel in each bin.
    """

    def __init__(self, theta, nside=NSIDE, lmax=LMAX, model="tinker", n_resolved=None, cosmo=None):
        """Computes the grids, the GLASS spectra and the contents of the sub-shells.

        Args:
            theta (array-like): the 6 parameters, in the order of PARAM_NAMES (A_fg, used by the
                instrument, is ignored here).
            nside (int): HEALPix resolution.
            lmax (int): largest multipole of the GLASS spectra.
            model (str): halo mass function and bias, "tinker" or "sheth99".
            n_resolved (int or None): mean number of resolved sources over the sky, which sets flux_cut;
                None: no resolved source.
            cosmo (pyccl.Cosmology or None): cosmology; None: made from theta.
        """
        om, s8, lmmin, alpha, bg, _ = [float(t) for t in theta]
        self.theta, self.nside, self.lmax, self.bg = np.asarray(theta, float), nside, lmax, bg
        self.cosmo = make_cosmo(om, s8) if cosmo is None else cosmo
        self.z_matter, self.z_flux = shell_edges()
        self.shells = make_shells(self.z_matter)
        nk = len(self.shells)
        cls = glass.discretized_cls(shell_matter_cls(self.cosmo, self.shells, lmax), nside=nside, lmax=lmax)
        self.cls_m = list(cls)                                          # pixel window included
        self.contents = subshell_contents(self.cosmo, self.z_flux, lmmin, alpha, nside, model)
        self.parent = np.searchsorted(self.z_matter, [c["zc"] for c in self.contents]) - 1
        fb, f = np.zeros(nk), np.zeros(nk)
        for c, k in zip(self.contents, self.parent):
            fb[k] += (c["nbar"] * c["flux"] * c["bias"]).sum()
            f[k] += (c["nbar"] * c["flux"]).sum()
        self.b_gamma, self.mean_flux = fb / f, f.sum()
        self.fields = [glass.grf.Lognormal(1.0) for _ in range(2 * nk)]
        gls = glass.solve_gaussian_spectra(self.fields, tracer_cls(self.cls_m, self.b_gamma, bg))
        # gamma_k and gal_k follow the same matter (correlation 1): the covariance is only semi-definite.
        # The zero eigenvalues are raised to 1e-6 x the largest one (correlation 0.999999).
        self.gls = glass.regularized_spectra(gls, method="clip", rtol=1e-6)
        self.flux_cut = None if n_resolved is None else resolved_flux_cut(self.contents, n_resolved, nside)
        self.groups = []
        for k in range(nk):
            subs = [c for c, p in zip(self.contents, self.parent) if p == k]
            nb = np.concatenate([c["nbar"] for c in subs])
            fl = np.concatenate([c["flux"] for c in subs])
            rare = nb < RARE
            self.groups.append({"rare_nbar": nb[rare], "rare_flux": fl[rare],
                                "mean": (nb * fl)[~rare].sum(), "var": (nb * fl ** 2)[~rare].sum(),
                                "gal_frac": sum(c["gal_frac"] for c in subs)})
        self.ngal = GALAXIES_PER_SR * hp.nside2pixarea(nside)

    def simulate(self, seed=None):
        """One realisation: extragalactic flux map (all sources), galaxy counts,
        pixels of the resolved sources. The halos are drawn in two regimes, without changing the statistics:
          * rare (fewer than one per pixel on average; they carry > 99 % of the Poisson term): exact
            Poisson, in two steps, the number of rare halos per pixel ~ Poisson(sum_c n_c (1 + delta)),
            then the category (mass, sub-shell) of each one, with probability proportional to n_c;
          * abundant and faint: Gaussian limit of their sum, same mean sum n F (1 + delta)
            and same variance sum n F^2 (1 + delta) in each pixel.

        Args:
            seed (int or None): seed of the random generator (np.random.default_rng).

        Returns:
            dict: "flux" (extragalactic flux of each pixel, (npix,), code units), "gal_counts" (galaxy
            counts, (N_GAL_BINS, npix)) and "bright_pix" (pixel of each resolved source, repeats allowed;
            empty without flux_cut).
        """
        rng = np.random.default_rng(seed)
        npix = hp.nside2npix(self.nside)
        flux, gal, bright = np.zeros(npix), np.zeros((N_GAL_BINS, npix)), []
        maps = glass.generate(self.fields, self.gls, self.nside, ncorr=1, rng=rng)
        for g in self.groups:
            x_gam, x_gal = 1.0 + next(maps), 1.0 + next(maps)
            n_pix = rng.poisson(g["rare_nbar"].sum() * x_gam)
            cat = rng.choice(len(g["rare_nbar"]), size=n_pix.sum(), p=g["rare_nbar"] / g["rare_nbar"].sum())
            pix_of_halo = np.repeat(np.arange(npix), n_pix)
            flux += np.bincount(pix_of_halo, weights=g["rare_flux"][cat], minlength=npix)
            if self.flux_cut is not None:
                bright.append(pix_of_halo[g["rare_flux"][cat] > self.flux_cut])
            flux += g["mean"] * x_gam + np.sqrt(g["var"] * x_gam) * rng.standard_normal(npix)
            for j in range(N_GAL_BINS):
                if g["gal_frac"][j] > 0:
                    gal[j] += rng.poisson(self.ngal * g["gal_frac"][j] * x_gal)
        return {"flux": flux, "gal_counts": gal,
                "bright_pix": np.concatenate(bright) if bright else np.array([], int)}

    def discrete_theory(self):
        """Spectra that simulate() must give back exactly on average, before the instrument:
        delta_eg = flux / mean_flux - 1 (all sources) and delta of the galaxies, noises included.
        C^XY = sum_k W_X,k W_Y,k C_k (+ Poisson of the sources, + shot noise of the galaxies).

        Returns:
            dict: "egeg", "egG1", "egG2", "G1G1", "G1G2", "G2G2": C_ell for ell = 0..lmax, arrays
            (lmax + 1,), with C_0 = C_1 = 0.
        """
        nk = len(self.shells)
        w = np.zeros((1 + N_GAL_BINS, nk))
        for c, k in zip(self.contents, self.parent):
            w[0, k] += (c["nbar"] * c["flux"] * c["bias"]).sum() / self.mean_flux
            w[1:, k] += self.bg * c["gal_frac"]
        cmm = np.array(self.cls_m)
        names = ["eg"] + [f"G{j + 1}" for j in range(N_GAL_BINS)]
        out = {}
        for i in range(len(names)):
            for j in range(i, len(names)):
                cl = (w[i] * w[j]) @ cmm
                if i == j:
                    cl = cl + (realised_poisson(self.contents, self.nside) if i == 0 else 1 / GALAXIES_PER_SR)
                cl[:2] = 0.0
                out[names[i] + names[j]] = cl
        return out
