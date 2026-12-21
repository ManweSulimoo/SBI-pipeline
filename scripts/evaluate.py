"""
evaluate.py -- Precision and calibration of the posteriors, comparison of the variants.

    python scripts/evaluate.py          # -> results/metrics.json, results/figs/{corner_fid,calibration}.png,
                                        #    results/evaluate.log (the log, also shown on the console)

On the test simulations (never seen during training):
  * bound on the mutual information I(theta ; x) >= H(theta) + E[log q(theta | x)] (Barber-Agakov), in nats;
  * paired gains between variants (same simulations): what the galaxies and the pixel distribution bring;
  * contraction 1 - Var_post / Var_prior, R^2 of the posterior mean;
  * calibration: coverage at 68 and 95 %, coverage curves per parameter (ranks, as in SBC), TARP;
  * contours on a simulated observation at the fiducial point.
"""
import json
import logging
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402
from scipy.ndimage import gaussian_filter           # noqa: E402

warnings.filterwarnings("ignore")
from sbi.diagnostics import check_tarp, run_tarp    # noqa: E402

from gammasbi.config import PARAM_NAMES, PRIOR_HIGH, PRIOR_LOW, THETA_FID     # noqa: E402
from gammasbi.inference import NAMES, VARIANTS, load_posterior, log_q, select_x   # noqa: E402
from gammasbi.logging_utils import setup_logging                                   # noqa: E402

log = logging.getLogger("evaluate")
N_EVAL, N_SAMP = 300, 1000
LABELS = [r"$\Omega_m$", r"$\sigma_8$", r"$\log_{10}M_{\min}$", r"$\alpha$", r"$b_g$", r"$A_{\rm fg}$"]
COLORS = {"fermi_cl": "#9aa0a6", "fermi_cl_pdf": "#5f6368", "joint_cl": "#e8710a", "joint_cl_pdf": "#1a73e8"}
PAIRS = [("joint_cl", "fermi_cl"), ("joint_cl_pdf", "fermi_cl_pdf"),
         ("fermi_cl_pdf", "fermi_cl"), ("joint_cl_pdf", "joint_cl")]


def corner(samples, path, truth=THETA_FID):
    """Corner plot of the posterior samples of each variant ({variant: array (n, 6)}), saved to path."""
    n = len(PARAM_NAMES)
    fig, axes = plt.subplots(n, n, figsize=(2.1 * n, 2.1 * n))
    rng = [(PRIOR_LOW[i], PRIOR_HIGH[i]) for i in range(n)]
    for v, s in samples.items():
        for i in range(n):
            for j in range(n):
                ax = axes[i, j]
                if j > i:
                    ax.axis("off")
                    continue
                if i == j:
                    ax.hist(s[:, i], 30, range=rng[i], histtype="step", density=True, color=COLORS[v], lw=1.5)
                    ax.axvline(truth[i], color="k", lw=0.8)
                    ax.set_yticks([])
                else:
                    h, xe, ye = np.histogram2d(s[:, j], s[:, i], 30, range=[rng[j], rng[i]])
                    h = gaussian_filter(h, 1.5).T
                    hs = np.sort(h.ravel())[::-1]
                    c = np.cumsum(hs) / hs.sum()
                    levels = sorted({hs[np.searchsorted(c, 0.95)], hs[np.searchsorted(c, 0.68)]})
                    ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), h, levels, colors=COLORS[v])
                    ax.plot(truth[j], truth[i], "k+", ms=8)
                ax.xaxis.set_major_locator(plt.MaxNLocator(3))
                ax.yaxis.set_major_locator(plt.MaxNLocator(3))
                if i == n - 1:
                    ax.set_xlabel(LABELS[j])
                if j == 0 and i > 0:
                    ax.set_ylabel(LABELS[i])
    for v in samples:
        axes[0, n - 1].plot([], [], color=COLORS[v], label=NAMES[v])
    axes[0, n - 1].legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(data="data", res="results", seed=0):
    """Evaluates the trained variants on the test simulations: metrics.json, fid_samples.npz and the figures."""
    os.makedirs(f"{res}/figs", exist_ok=True)
    setup_logging(log.name, f"{res}/evaluate.log")
    torch.set_num_threads(os.cpu_count())
    torch.manual_seed(seed)                     # reproducible posterior samples (coverage, TARP, contours)
    test, fid = np.load(f"{data}/test.npz"), np.load(f"{data}/fid.npz")
    n_eval = min(N_EVAL, len(test["theta"]))
    theta_all = torch.tensor(test["theta"], dtype=torch.float32)
    th = test["theta"][:n_eval]
    prior_var = (PRIOR_HIGH - PRIOR_LOW) ** 2 / 12
    log_vol = np.log(PRIOR_HIGH - PRIOR_LOW).sum()
    variants = [v for v in VARIANTS if os.path.exists(f"{res}/posterior_{v}.pt")]
    metrics, lq, fid_samples, ranks = {}, {}, {}, {}
    for v in variants:
        post = load_posterior(f"{res}/posterior_{v}.pt")
        x_all = select_x(test, v)
        x = x_all[:n_eval]
        s = post.sample_batched((N_SAMP,), x=x, show_progress_bars=False).numpy()
        mean, var = s.mean(0), s.var(0)
        lo68, hi68 = np.quantile(s, [0.16, 0.84], axis=0)
        lo95, hi95 = np.quantile(s, [0.025, 0.975], axis=0)
        ranks[v] = (s < th[None]).mean(0)
        n_tarp = min(200, n_eval)
        ecp, alpha = run_tarp(theta_all[:n_tarp], x[:n_tarp], post, num_posterior_samples=500, show_progress_bar=False)
        atc, ks_p = check_tarp(ecp, alpha)
        lq[v] = log_q(post, theta_all, x_all)
        metrics[v] = dict(
            mi_lower_nats=float(lq[v].mean() + log_vol), mi_err=float(lq[v].std() / np.sqrt(len(lq[v]))),
            contraction=dict(zip(PARAM_NAMES, (1 - var.mean(0) / prior_var).tolist())),
            r2=dict(zip(PARAM_NAMES, (1 - ((mean - th) ** 2).mean(0) / th.var(0)).tolist())),
            cov68=dict(zip(PARAM_NAMES, ((th > lo68) & (th < hi68)).mean(0).tolist())),
            cov95=dict(zip(PARAM_NAMES, ((th > lo95) & (th < hi95)).mean(0).tolist())),
            tarp_atc=float(atc), tarp_ks_p=float(ks_p),
            tarp_ecp=np.asarray(ecp).tolist(), tarp_alpha=np.asarray(alpha).tolist())
        fid_samples[v] = post.sample((20000,), x=select_x(fid, v)[0], show_progress_bars=False).numpy()
        m = metrics[v]
        log.info("%-13s I >= %.2f ± %.2f nats | contraction %s | cov68 %s | TARP p = %.2f", v, m["mi_lower_nats"],
                 m["mi_err"], np.round(list(m["contraction"].values()), 2), np.round(list(m["cov68"].values()), 2),
                 m["tarp_ks_p"])
    metrics["paired_gain_nats"] = {f"{a} - {b}": [float((lq[a] - lq[b]).mean()), float((lq[a] - lq[b]).std() / np.sqrt(len(lq[a])))]
                                   for a, b in PAIRS if a in lq and b in lq}
    log.info("paired gains (nats): %s", {k: np.round(val, 2).tolist() for k, val in metrics["paired_gain_nats"].items()})
    json.dump(metrics, open(f"{res}/metrics.json", "w"), indent=1)
    np.savez(f"{res}/fid_samples.npz", **fid_samples)

    corner(fid_samples, f"{res}/figs/corner_fid.png")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
    axes = axes.ravel()
    axes[-1].axis("off")
    lev = np.linspace(0, 1, 51)
    for v in variants:
        for k in range(len(PARAM_NAMES)):
            axes[k].plot(lev, [(np.abs(ranks[v][:, k] - 0.5) < l / 2).mean() for l in lev], color=COLORS[v])
        axes[6].plot(metrics[v]["tarp_alpha"], metrics[v]["tarp_ecp"], color=COLORS[v], label=NAMES[v])
    for k in range(7):
        axes[k].plot([0, 1], [0, 1], "k:", lw=1)
        axes[k].set_title(LABELS[k] if k < 6 else "TARP (joint)")
        axes[k].set_xlabel("nominal level")
    axes[0].set_ylabel("empirical coverage")
    axes[4].set_ylabel("empirical coverage")
    axes[6].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{res}/figs/calibration.png", dpi=130)


if __name__ == "__main__":
    main()
