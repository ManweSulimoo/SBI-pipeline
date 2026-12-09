"""
latent.py -- Que contiennent les 16 nombres appris ? Et détectent-ils une observation hors modèle ?

    python scripts/latent.py        # -> results/latent.json, results/figs/latent_misspec.png

1. Sondes linéaires : prédire, par régression linéaire sur le latent, theta et des quantités que le
   réseau n'a jamais vues (biais gamma effectif, terme de Poisson non résolu, fraction résolue).
2. Mauvaise spécification : distance de Mahalanobis du latent d'une observation à la distribution
   des latents d'entraînement ; seuil à 5 % de fausses alarmes ; taux de détection pour des
   observations au point fiduciel « standard » (témoin), « bubble » et « bright_ps » (hors modèle),
   et biais du posterior sur ces observations, en écarts-types.
"""
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from sklearn.linear_model import RidgeCV              # noqa: E402
from sklearn.pipeline import make_pipeline            # noqa: E402
from sklearn.preprocessing import StandardScaler      # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gammasbi.config import PARAM_NAMES, THETA_FID                         # noqa: E402
from gammasbi.inference import NAMES, VARIANTS, embedder, load_posterior, select_x   # noqa: E402
from gammasbi.summaries import AUX_NAMES                                   # noqa: E402


def main(data="data", res="results"):
    os.makedirs(f"{res}/figs", exist_ok=True)
    train, test = np.load(f"{data}/train.npz"), np.load(f"{data}/test.npz")
    obs = {k: np.load(f"{data}/{f}.npz") for k, f in
           [("standard", "fid"), ("bubble", "fid_bubble"), ("bright_ps", "fid_bright")] if os.path.exists(f"{data}/{f}.npz")}
    variants = [v for v in VARIANTS if os.path.exists(f"{res}/posterior_{v}.pt")]
    out = {"probe_r2": {}, "misspec": {}}
    targets = np.concatenate([test["theta"], test["aux"]], 1)
    tnames = PARAM_NAMES + AUX_NAMES
    n_fit = int(0.7 * len(targets))
    d2_all = {}
    for v in variants:
        post = load_posterior(f"{res}/posterior_{v}.pt")
        f = embedder(post)
        t = f(select_x(test, v))
        r2 = []
        for k in range(targets.shape[1]):
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(t[:n_fit], targets[:n_fit, k])
            r2.append(float(m.score(t[n_fit:], targets[n_fit:, k])))
        out["probe_r2"][v] = dict(zip(tnames, r2))
        print(f"sondes  {v:13s}", {k: round(x, 2) for k, x in zip(tnames, r2)}, flush=True)

        ref = f(select_x(train, v))
        mu, ci = ref.mean(0), np.linalg.pinv(np.cov(ref, rowvar=False))
        d2 = lambda z: np.einsum("ij,jk,ik->i", z - mu, ci, z - mu)     # noqa: E731
        thr = np.quantile(d2(ref), 0.95)
        r, d2_all[v] = {}, {"référence (entraînement)": d2(ref)}
        for case, dat in obs.items():
            x = select_x(dat, v)
            d2_all[v][case] = d2(f(x))
            r[f"alarme_{case}"] = float((d2_all[v][case] > thr).mean())
            pulls = []
            for xo in x[:20]:
                s = post.sample((1000,), x=xo, show_progress_bars=False).numpy()
                pulls.append((s.mean(0) - THETA_FID) / s.std(0))
            r[f"biais_{case}"] = dict(zip(PARAM_NAMES, np.mean(pulls, 0).tolist()))
        out["misspec"][v] = r
        print(f"alarmes {v:13s}", {k: round(x, 2) for k, x in r.items() if k.startswith("alarme")}, flush=True)
    json.dump(out, open(f"{res}/latent.json", "w"), indent=1)

    fig, axes = plt.subplots(1, len(variants), figsize=(4.5 * len(variants), 3.5), squeeze=False)
    for ax, v in zip(axes[0], variants):
        allv = np.concatenate(list(d2_all[v].values()))
        bins = np.logspace(np.log10(max(allv.min(), 1e-1)), np.log10(allv.max()), 40)
        for case, dd in d2_all[v].items():
            ax.hist(dd, bins, histtype="step", density=True, lw=1.5, label=case)
        ax.axvline(np.quantile(d2_all[v]["référence (entraînement)"], 0.95), color="k", ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("distance de Mahalanobis² dans le latent")
        ax.set_title(NAMES[v])
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{res}/figs/latent_misspec.png", dpi=130)


if __name__ == "__main__":
    main()
