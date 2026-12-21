"""
latent_pca.py -- Seeing the latent space: PCA of the 16 learned numbers, coloured by the physical quantities.

    python scripts/latent_pca.py                      # joint_cl_pdf variant
    python scripts/latent_pca.py --variant fermi_cl   # another variant

Outputs: results/figs/latent_pca_<variant>.png and, in the log (console and results/latent_pca.log), the
variance explained by each component and its correlation with theta and with the hidden quantities.

How to read it: each point is a test simulation, placed by its first two principal
components. A colour that varies smoothly along an axis = the latent space encodes this
quantity in this direction. The crosses are the observations at the fiducial point (standard,
bubble, bright_ps): if they overlap, the misspecification is invisible in this plane.
"""
import argparse
import logging
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
from sklearn.decomposition import PCA               # noqa: E402
from sklearn.preprocessing import StandardScaler    # noqa: E402

warnings.filterwarnings("ignore")
from gammasbi.config import PARAM_NAMES                                   # noqa: E402
from gammasbi.inference import NAMES, embedder, load_posterior, select_x  # noqa: E402
from gammasbi.logging_utils import setup_logging                          # noqa: E402
from gammasbi.summaries import AUX_NAMES                                  # noqa: E402

log = logging.getLogger("latent_pca")
COLOR_BY = [("log10_poisson_unres", "log₁₀ unresolved Poisson"), ("b_gamma_eff", "effective b_γ"),
            ("resolved_fraction", "resolved fraction"), ("A_fg", "A_fg"), ("Omega_m", "Ω_m"), ("b_g", "b_g")]


def main():
    """Command line: PCA of the latent space of one variant, figure and correlations in the terminal."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="joint_cl_pdf", choices=list(NAMES))
    ap.add_argument("--data", default="data")
    ap.add_argument("--res", default="results")
    a = ap.parse_args()
    setup_logging(log.name, f"{a.res}/latent_pca.log")

    post = load_posterior(f"{a.res}/posterior_{a.variant}.pt")
    f = embedder(post)
    test = np.load(f"{a.data}/test.npz")
    targets = dict(zip(PARAM_NAMES + AUX_NAMES, np.concatenate([test["theta"], test["aux"]], 1).T))

    # PCA on the latent vectors of the test simulations (standardised: each dimension counts equally)
    t = f(select_x(test, a.variant))
    scaler = StandardScaler().fit(t)
    pca = PCA().fit(scaler.transform(t))
    z = pca.transform(scaler.transform(t))
    obs = {}
    for case, name in [("standard", "fid"), ("bubble", "fid_bubble"), ("bright_ps", "fid_bright")]:
        if os.path.exists(f"{a.data}/{name}.npz"):
            obs[case] = pca.transform(scaler.transform(f(select_x(np.load(f"{a.data}/{name}.npz"), a.variant))))

    ev = pca.explained_variance_ratio_
    log.info("explained variance: %s", "  ".join(f"PC{i + 1} {v:.0%}" for i, v in enumerate(ev[:6])))
    table = [f"{'correlation':20s}" + "".join(f"{f'PC{i + 1}':>8s}" for i in range(4))]
    table += [f"{k:20s}" + "".join(f"{np.corrcoef(z[:, i], v)[0, 1]:8.2f}" for i in range(4)) for k, v in targets.items()]
    log.info("correlation of the principal components with theta and the hidden quantities:\n%s", "\n".join(table))

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    axes = axes.ravel()
    axes[0].bar(np.arange(1, len(ev) + 1), ev, color="0.5")
    axes[0].plot(np.arange(1, len(ev) + 1), np.cumsum(ev), "k.-", lw=1)
    axes[0].set_xlabel("component"); axes[0].set_ylabel("explained variance (bars) and cumulative")
    axes[0].set_title(f"latent space of {NAMES[a.variant]}")
    for ax, (key, lab) in zip(axes[1:7], COLOR_BY):
        sc = ax.scatter(z[:, 0], z[:, 1], c=targets[key], s=6, cmap="viridis")
        fig.colorbar(sc, ax=ax, label=lab)
        ax.set_xlabel(f"PC1 ({ev[0]:.0%})"); ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
    ax = axes[7]
    ax.scatter(z[:, 0], z[:, 1], s=4, color="0.8", label="test simulations")
    for (case, zz), c in zip(obs.items(), ["C0", "C2", "C3"]):
        ax.scatter(zz[:, 0], zz[:, 1], s=14, marker="x", color=c, label=case)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=8)
    ax.set_title("observations at the fiducial point")
    fig.tight_layout()
    os.makedirs(f"{a.res}/figs", exist_ok=True)
    path = f"{a.res}/figs/latent_pca_{a.variant}.png"
    fig.savefig(path, dpi=130)
    log.info("figure: %s", path)


if __name__ == "__main__":
    main()
