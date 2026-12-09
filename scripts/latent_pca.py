"""
latent_pca.py -- Voir l'espace latent : ACP des 16 nombres appris, colorée par les quantités physiques.

    python scripts/latent_pca.py                      # variante joint_cl_pdf
    python scripts/latent_pca.py --variant fermi_cl   # une autre variante

Sorties : results/figs/latent_pca_<variante>.png et, dans le terminal, la variance expliquée par
chaque composante et sa corrélation avec theta et les quantités cachées.

Lecture : chaque point est une simulation test, placée par ses deux premières composantes
principales. Une couleur qui varie de façon régulière le long d'un axe = le latent encode cette
quantité dans cette direction. Les croix sont les observations au point fiduciel (standard,
bubble, bright_ps) : si elles se superposent, la mauvaise spécification est invisible dans ce plan.
"""
import argparse
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
from sklearn.decomposition import PCA               # noqa: E402
from sklearn.preprocessing import StandardScaler    # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gammasbi.config import PARAM_NAMES                                   # noqa: E402
from gammasbi.inference import NAMES, embedder, load_posterior, select_x  # noqa: E402
from gammasbi.summaries import AUX_NAMES                                  # noqa: E402

COLOR_BY = [("log10_poisson_unres", "log₁₀ Poisson non résolu"), ("b_gamma_eff", "b_γ effectif"),
            ("resolved_fraction", "fraction résolue"), ("A_fg", "A_fg"), ("Omega_m", "Ω_m"), ("b_g", "b_g")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="joint_cl_pdf", choices=list(NAMES))
    ap.add_argument("--data", default="data")
    ap.add_argument("--res", default="results")
    a = ap.parse_args()

    post = load_posterior(f"{a.res}/posterior_{a.variant}.pt")
    f = embedder(post)
    test = np.load(f"{a.data}/test.npz")
    targets = dict(zip(PARAM_NAMES + AUX_NAMES, np.concatenate([test["theta"], test["aux"]], 1).T))

    # ACP sur le latent des simulations test (centré-réduit : chaque dimension compte autant)
    t = f(select_x(test, a.variant))
    scaler = StandardScaler().fit(t)
    pca = PCA().fit(scaler.transform(t))
    z = pca.transform(scaler.transform(t))
    obs = {}
    for case, name in [("standard", "fid"), ("bubble", "fid_bubble"), ("bright_ps", "fid_bright")]:
        if os.path.exists(f"{a.data}/{name}.npz"):
            obs[case] = pca.transform(scaler.transform(f(select_x(np.load(f"{a.data}/{name}.npz"), a.variant))))

    ev = pca.explained_variance_ratio_
    print("variance expliquée : " + "  ".join(f"PC{i + 1} {v:.0%}" for i, v in enumerate(ev[:6])))
    print(f"\n{'corrélation':20s}" + "".join(f"{f'PC{i + 1}':>8s}" for i in range(4)))
    for k, v in targets.items():
        print(f"{k:20s}" + "".join(f"{np.corrcoef(z[:, i], v)[0, 1]:8.2f}" for i in range(4)))

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    axes = axes.ravel()
    axes[0].bar(np.arange(1, len(ev) + 1), ev, color="0.5")
    axes[0].plot(np.arange(1, len(ev) + 1), np.cumsum(ev), "k.-", lw=1)
    axes[0].set_xlabel("composante"); axes[0].set_ylabel("variance expliquée (barres) et cumulée")
    axes[0].set_title(f"latent de {NAMES[a.variant]}")
    for ax, (key, lab) in zip(axes[1:7], COLOR_BY):
        sc = ax.scatter(z[:, 0], z[:, 1], c=targets[key], s=6, cmap="viridis")
        fig.colorbar(sc, ax=ax, label=lab)
        ax.set_xlabel(f"PC1 ({ev[0]:.0%})"); ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
    ax = axes[7]
    ax.scatter(z[:, 0], z[:, 1], s=4, color="0.8", label="simulations test")
    for (case, zz), c in zip(obs.items(), ["C0", "C2", "C3"]):
        ax.scatter(zz[:, 0], zz[:, 1], s=14, marker="x", color=c, label=case)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=8)
    ax.set_title("observations au point fiduciel")
    fig.tight_layout()
    os.makedirs(f"{a.res}/figs", exist_ok=True)
    path = f"{a.res}/figs/latent_pca_{a.variant}.png"
    fig.savefig(path, dpi=130)
    print(f"\nfigure : {path}")


if __name__ == "__main__":
    main()
