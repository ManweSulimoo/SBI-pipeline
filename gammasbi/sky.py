"""
sky.py -- Le ciel extragalactique simulé avec GLASS : couches lognormales et sources discrètes.

Deux grilles en redshift entre z = 0.05 et 1.35 :
  * couches de MATIÈRE (~200 Mpc/h, 13 couches, un bord à la frontière des bins de galaxies) :
    dans chacune, deux champs lognormaux corrélés tirés par GLASS, un pour les halos émetteurs
    (biais b_gamma,k, moyenne de b(M) pondérée par le flux) et un pour les galaxies (biais b_g),
    de spectres b^2 C_k, b_g^2 C_k et b_gamma,k b_g C_k (C_k : C_ell de matière de la couche,
    CCL, Limber). Toujours > -1 par construction : pas de biais linéaire 1 + b delta à tronquer
    (ce qui fausserait l'agrégation des halos massifs, b ~ 3 à 6). Plus fines, les couches
    seraient trop contrastées près de nous pour qu'un biais linéaire ait un sens ;
  * sous-couches de FLUX (10 % de la distance chacune, 42 sous-couches) : elles fixent la distance,
    donc le flux, de chaque halo. Le terme de Poisson est dominé par les sources proches, dont le
    flux varie vite avec la distance : il faut des sous-couches fines près de nous.

Dans chaque sous-couche et chaque pixel : pour chaque masse M > M_min, un nombre entier de halos
N ~ Poisson(n(M) dV (1 + delta_gamma)), chacun de flux F(M, z) ; et N_gal ~ Poisson(n_g dV (1 + delta_g)).
Le terme de Poisson des sources apparaît de lui-même, avec sa vraie amplitude.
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


# ---------------------------------------------------------------- grilles en redshift
def shell_edges(matter_dchi=MATTER_DCHI, flux_dlnchi=FLUX_DLNCHI, cosmo_ref=None):
    """Bords en redshift des couches de matière et des sous-couches de flux (les premiers font partie
    des seconds). Placés avec une cosmologie de référence : une grille de calcul, pas un paramètre."""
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
    """Une fenêtre GLASS en créneau (poids uniforme en z) par couche."""
    return [glass.RadialWindow(np.linspace(z0, z1, nz), np.ones(nz), 0.5 * (z0 + z1))
            for z0, z1 in zip(edges[:-1], edges[1:])]


def shell_matter_cls(cosmo, shells, lmax=LMAX):
    """C_ell de matière de chaque couche (CCL, Limber), ell = 0..lmax ; ell = 0, 1 prolongés par C_2
    (la transformation lognormale en a besoin ; 0 imposerait un dipôle gaussien négatif)."""
    ell = np.arange(2, lmax + 1)
    out = []
    for sh in shells:
        tr = ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(sh.za, sh.wa), bias=(sh.za, np.ones_like(sh.za)))
        cl = ccl.angular_cl(cosmo, tr, tr, ell)
        out.append(np.concatenate([[cl[0], cl[0]], cl]))
    return out


def tracer_cls(cls_m, b_gamma, b_gal):
    """Spectres des champs (gamma_0, gal_0, gamma_1, gal_1, ...) dans l'ordre GLASS des paires
    (i, i), (i, i-1), ..., (i, 0) ; nuls entre couches différentes (disjointes, Limber)."""
    nk = len(cls_m)
    amp = np.ravel(np.column_stack([b_gamma, np.full(nk, b_gal)]))
    cls = []
    for i in range(2 * nk):
        for j in range(i, -1, -1):
            cls.append(amp[i] * amp[j] * cls_m[i // 2] if i // 2 == j // 2 else np.zeros_like(cls_m[0]))
    return cls


# ---------------------------------------------------------------- contenu des sous-couches
def subshell_contents(cosmo, z_flux, lmmin, alpha, nside=NSIDE, model="tinker"):
    """Par sous-couche : halos émetteurs moyens par pixel et par masse, biais, flux, et fraction des
    galaxies de chaque bin qui s'y trouve."""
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
    """Terme de Poisson des sources réalisé par les sous-couches [sr] (F <= flux_cut si donné)."""
    keep = (lambda c: c["flux"] <= flux_cut) if flux_cut is not None else (lambda c: slice(None))
    s1 = sum((c["nbar"] * c["flux"])[keep(c)].sum() for c in contents)
    s2 = sum((c["nbar"] * c["flux"] ** 2)[keep(c)].sum() for c in contents)
    return s2 / s1 ** 2 * hp.nside2pixarea(nside)


def resolved_flux_cut(contents, n_resolved, nside=NSIDE):
    """Seuil de flux au-dessus duquel il y a n_resolved halos en moyenne sur le ciel : les sources
    « détectées » (l'équivalent du catalogue 4FGL), qui seront masquées."""
    nb = np.concatenate([c["nbar"] for c in contents]) * hp.nside2npix(nside)
    fl = np.concatenate([c["flux"] for c in contents])
    order = np.argsort(fl)[::-1]
    i = np.searchsorted(np.cumsum(nb[order]), n_resolved)
    return fl[order][min(i, len(fl) - 1)]


# ---------------------------------------------------------------- simulation
class GlassSky:
    """Prépare ce qui ne dépend que de theta (grilles, spectres GLASS, contenu des couches),
    puis simule autant de réalisations que voulu (GlassSky(theta).simulate(seed))."""

    def __init__(self, theta, nside=NSIDE, lmax=LMAX, model="tinker", n_resolved=None, cosmo=None):
        om, s8, lmmin, alpha, bg, _ = [float(t) for t in theta]
        self.theta, self.nside, self.lmax, self.bg = np.asarray(theta, float), nside, lmax, bg
        self.cosmo = make_cosmo(om, s8) if cosmo is None else cosmo
        self.z_matter, self.z_flux = shell_edges()
        self.shells = make_shells(self.z_matter)
        nk = len(self.shells)
        cls = glass.discretized_cls(shell_matter_cls(self.cosmo, self.shells, lmax), nside=nside, lmax=lmax)
        self.cls_m = list(cls)                                          # fenêtre du pixel incluse
        self.contents = subshell_contents(self.cosmo, self.z_flux, lmmin, alpha, nside, model)
        self.parent = np.searchsorted(self.z_matter, [c["zc"] for c in self.contents]) - 1
        fb, f = np.zeros(nk), np.zeros(nk)
        for c, k in zip(self.contents, self.parent):
            fb[k] += (c["nbar"] * c["flux"] * c["bias"]).sum()
            f[k] += (c["nbar"] * c["flux"]).sum()
        self.b_gamma, self.mean_flux = fb / f, f.sum()
        self.fields = [glass.grf.Lognormal(1.0) for _ in range(2 * nk)]
        gls = glass.solve_gaussian_spectra(self.fields, tracer_cls(self.cls_m, self.b_gamma, bg))
        # gamma_k et gal_k suivent la même matière (corrélation 1) : covariance seulement semi-définie.
        # On remonte les valeurs propres nulles à 1e-6 x la plus grande (corrélation 0.999999).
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
        """Une réalisation : carte de flux extragalactique (toutes sources), comptages de galaxies,
        pixels des sources résolues. Les halos sont tirés en deux régimes, sans changer la statistique :
          * rares (moins d'un par pixel en moyenne ; ils portent > 99 % du terme de Poisson) : Poisson
            exact, en deux temps, le nombre de halos rares par pixel ~ Poisson(sum_c n_c (1 + delta)),
            puis la catégorie (masse, sous-couche) de chacun, de probabilité proportionnelle à n_c ;
          * abondants et faibles : limite gaussienne de leur somme, même moyenne sum n F (1 + delta)
            et même variance sum n F^2 (1 + delta) dans chaque pixel."""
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
        """Spectres que simulate() doit redonner exactement en moyenne, avant l'instrument :
        delta_eg = flux / mean_flux - 1 (toutes sources) et delta des galaxies, bruits compris.
        C^XY = sum_k W_X,k W_Y,k C_k (+ Poisson des sources, + bruit de grenaille des galaxies)."""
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
