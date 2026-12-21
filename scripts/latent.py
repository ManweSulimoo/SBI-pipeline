"""
latent.py -- What do the 16 learned numbers contain? And do they detect an out-of-model observation?

    python scripts/latent.py        # -> results/latent.json, results/figs/latent_misspec.png,
                                    #    results/latent.log (the log, also shown on the console)

1. Linear probes: predict, by linear regression on the latent space, theta and quantities that the
   network has never seen (effective gamma bias, unresolved Poisson term, resolved fraction).
2. Misspecification: Mahalanobis distance from the latent vector of an observation to the distribution
   of the training latent vectors; threshold at 5 % false alarms; detection rate for
   observations at the fiducial point, "standard" (control), "bubble" and "bright_ps" (out of model),
   and bias of the posterior on these observations, in standard deviations.
"""
import json
import logging
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
from sklearn.linear_model import RidgeCV              # noqa: E402
from sklearn.pipeline import make_pipeline            # noqa: E402
from sklearn.preprocessing import StandardScaler      # noqa: E402

warnings.filterwarnings("ignore")
from gammasbi.config import PARAM_NAMES, THETA_FID                         # noqa: E402
from gammasbi.inference import NAMES, VARIANTS, embedder, load_posterior, select_x   # noqa: E402
from gammasbi.logging_utils import setup_logging                           # noqa: E402
from gammasbi.summaries import AUX_NAMES                                   # noqa: E402

log = logging.getLogger("latent")


def main(data="data", res="results", seed=0):
    """Probes and misspecification test of the trained variants: latent.json and latent_misspec.png."""
    os.makedirs(f"{res}/figs", exist_ok=True)
    setup_logging(log.name, f"{res}/latent.log")
    torch.manual_seed(seed)                       # reproducible posterior samples (bias)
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
        log.info("probes  %-13s %s", v, {k: round(x, 2) for k, x in zip(tnames, r2)})

        ref = f(select_x(train, v))
        mu, ci = ref.mean(0), np.linalg.pinv(np.cov(ref, rowvar=False))
        d2 = lambda z: np.einsum("ij,jk,ik->i", z - mu, ci, z - mu)     # noqa: E731
        thr = np.quantile(d2(ref), 0.95)
        r, d2_all[v] = {}, {"reference (training)": d2(ref)}
        for case, dat in obs.items():
            x = select_x(dat, v)
            d2_all[v][case] = d2(f(x))
            r[f"alarm_{case}"] = float((d2_all[v][case] > thr).mean())
            pulls = []
            for xo in x[:20]:
                s = post.sample((1000,), x=xo, show_progress_bars=False).numpy()
                pulls.append((s.mean(0) - THETA_FID) / s.std(0))
            r[f"bias_{case}"] = dict(zip(PARAM_NAMES, np.mean(pulls, 0).tolist()))
        out["misspec"][v] = r
        log.info("alarms  %-13s %s", v, {k: round(x, 2) for k, x in r.items() if k.startswith("alarm")})
    json.dump(out, open(f"{res}/latent.json", "w"), indent=1)

    fig, axes = plt.subplots(1, len(variants), figsize=(4.5 * len(variants), 3.5), squeeze=False)
    for ax, v in zip(axes[0], variants):
        allv = np.concatenate(list(d2_all[v].values()))
        bins = np.logspace(np.log10(max(allv.min(), 1e-1)), np.log10(allv.max()), 40)
        for case, dd in d2_all[v].items():
            ax.hist(dd, bins, histtype="step", density=True, lw=1.5, label=case)
        ax.axvline(np.quantile(d2_all[v]["reference (training)"], 0.95), color="k", ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("squared Mahalanobis distance in the latent space")
        ax.set_title(NAMES[v])
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{res}/figs/latent_misspec.png", dpi=130)


if __name__ == "__main__":
    main()
