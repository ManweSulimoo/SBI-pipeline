"""
config.py -- All the constants of the model, read from a single place by every module.

Units: "h units" everywhere in the code (k in h/Mpc, distances in Mpc/h, masses in Msun/h);
the conversions to the units of CCL (without h) are done in cosmo.py and halos.py.
"""
import numpy as np

# --- cosmology: fixed parameters (Omega_m and sigma_8 are inferred)
H = 0.7                        # h
N_S = 0.965                    # primordial spectral index
OMEGA_B = 0.049                # baryon density (Planck 2018)

# --- simulated volume and galaxies
Z_MIN, Z_MAX = 0.05, 1.35
GAL_BIN_EDGES = np.array([0.05, 0.55, 1.35])    # two galaxy bins, uniform n(z) in each

# --- emitting halos: mass grid [Msun/h]; a halo M > M_min emits L = (M / M_min)^alpha
LOG10M = np.linspace(10.5, 15.0, 28)

# --- inferred parameters and uniform prior
PARAM_NAMES = ["Omega_m", "sigma_8", "log10_Mmin", "alpha", "b_g", "A_fg"]
PRIOR_LOW = np.array([0.20, 0.60, 11.0, 0.5, 1.0, 0.0])
PRIOR_HIGH = np.array([0.40, 1.00, 13.5, 1.5, 2.5, 1.0])
THETA_FID = np.array([0.30, 0.80, 12.0, 1.0, 1.6, 0.3])

# --- HEALPix sphere
NSIDE = 128                    # 196 608 pixels of 0.46 deg
LMAX = 3 * NSIDE - 1           # maximum ell of the a_lm (simulation)
LMAX_USE = 2 * NSIDE           # maximum ell of the analysis: beyond it, map2alm loses accuracy
NLB = 16                       # width of the ell bands of the spectra
B_CUT_DEG = 30.0               # galactic mask: |b| > 30 deg is kept
APO_DEG = 1.0                  # apodisation of the masks [deg]

# --- mean densities [per sr]: 20 photons (> 1 GeV) and 60 galaxies per bin, per 0.5 deg pixel
PHOTONS_PER_SR = 20.0 / np.deg2rad(0.5) ** 2
GALAXIES_PER_SR = 60.0 / np.deg2rad(0.5) ** 2

# --- redshift grids of the simulator
MATTER_DCHI = 200.0            # thickness of the matter shells (GLASS fields) [Mpc/h]
FLUX_DLNCHI = 0.1              # thickness of the flux sub-shells, in ln chi (10 % of the distance)
RARE = 1.0                     # "rare" halo category: fewer than one halo per pixel on average

# --- Fermi-LAT
E_BANDS = np.array([1.0, 2.5, 6.0, 15.0, 100.0])   # band edges [GeV]
GAMMA_EG = 2.3                 # spectral index of the extragalactic sources (dN/dE ~ E^-2.3)
GAMMA_FG = 2.7                 # index of the galactic foreground
F_ISO = 0.3                    # isotropic fraction (residual cosmic rays, uncorrelated sources)
EXPOSURE_DIPOLE = 0.15         # relative exposure 1 + 0.15 sin(declination) (approximation)
N_RESOLVED = 1500              # "4FGL" sources detected over the whole sky
SRC_MASK_DEG = 1.5             # radius of the mask around each resolved source [deg]

# --- summaries
PDF_QUANTILES = np.array([0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
PDF_FWHM_DEG = 1.0             # smoothing of the gamma maps before their pixel distribution
