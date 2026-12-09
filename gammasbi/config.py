"""
config.py -- Toutes les constantes du modèle, lues au même endroit par chaque module.

Unités : « unités h » partout dans le code (k en h/Mpc, distances en Mpc/h, masses en Msun/h) ;
les conversions vers les unités de CCL (sans h) sont faites dans cosmo.py et halos.py.
"""
import numpy as np

# --- cosmologie : paramètres fixés (Omega_m et sigma_8 sont inférés)
H = 0.7                        # h
N_S = 0.965                    # indice spectral primordial
OMEGA_B = 0.049                # densité de baryons (Planck 2018)

# --- volume simulé et galaxies
Z_MIN, Z_MAX = 0.05, 1.35
GAL_BIN_EDGES = np.array([0.05, 0.55, 1.35])    # deux bins de galaxies, n(z) uniforme dans chacun

# --- halos émetteurs : grille de masse [Msun/h] ; un halo M > M_min émet L = (M / M_min)^alpha
LOG10M = np.linspace(10.5, 15.0, 28)

# --- paramètres inférés et prior uniforme
PARAM_NAMES = ["Omega_m", "sigma_8", "log10_Mmin", "alpha", "b_g", "A_fg"]
PRIOR_LOW = np.array([0.20, 0.60, 11.0, 0.5, 1.0, 0.0])
PRIOR_HIGH = np.array([0.40, 1.00, 13.5, 1.5, 2.5, 1.0])
THETA_FID = np.array([0.30, 0.80, 12.0, 1.0, 1.6, 0.3])

# --- sphère HEALPix
NSIDE = 128                    # 196 608 pixels de 0.46 deg
LMAX = 3 * NSIDE - 1           # ell maximal des a_lm (simulation)
LMAX_USE = 2 * NSIDE           # ell maximal de l'analyse : au-delà, map2alm perd en précision
NLB = 16                       # largeur des bandes en ell des spectres
B_CUT_DEG = 30.0               # masque galactique : on garde |b| > 30 deg
APO_DEG = 1.0                  # apodisation des masques [deg]

# --- densités moyennes [par sr] : 20 photons (> 1 GeV) et 60 galaxies par bin, par pixel de 0.5 deg
PHOTONS_PER_SR = 20.0 / np.deg2rad(0.5) ** 2
GALAXIES_PER_SR = 60.0 / np.deg2rad(0.5) ** 2

# --- grilles en redshift du simulateur
MATTER_DCHI = 200.0            # épaisseur des couches de matière (champs GLASS) [Mpc/h]
FLUX_DLNCHI = 0.1              # épaisseur des sous-couches de flux, en ln chi (10 % de la distance)
RARE = 1.0                     # catégorie de halos « rare » : moins d'un halo par pixel en moyenne

# --- Fermi-LAT
E_BANDS = np.array([1.0, 2.5, 6.0, 15.0, 100.0])   # bords des bandes [GeV]
GAMMA_EG = 2.3                 # indice spectral des sources extragalactiques (dN/dE ~ E^-2.3)
GAMMA_FG = 2.7                 # indice de l'avant-plan galactique
F_ISO = 0.3                    # fraction isotrope (rayons cosmiques mal rejetés, sources non corrélées)
EXPOSURE_DIPOLE = 0.15         # exposition relative 1 + 0.15 sin(déclinaison) (approximation)
N_RESOLVED = 1500              # sources « 4FGL » détectées sur tout le ciel
SRC_MASK_DEG = 1.5             # rayon du masque autour de chaque source résolue [deg]

# --- résumés
PDF_QUANTILES = np.array([0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
PDF_FWHM_DEG = 1.0             # lissage des cartes gamma avant leur distribution de pixels
