"""
inference.py -- NPE (bibliothèque sbi) : un MLP compresse les résumés en 16 nombres, un Neural
Spline Flow modélise p(theta | ces 16 nombres) ; les deux sont entraînés ensemble en maximisant
log q(theta | x), ce qui maximise une borne de l'information mutuelle I(theta ; t(x)) (VMIM).

Quatre variantes, même réseau, seule l'entrée change :
    fermi_cl      : Fermi seul, 10 spectres gamma x gamma                    -> 160 nombres
    fermi_cl_pdf  : + distribution des pixels gamma (6 quantiles x 4 bandes)  -> 184
    joint_cl      : Fermi + galaxies, 21 spectres                             -> 336
    joint_cl_pdf  : + distribution des pixels gamma                           -> 360
"""
import time

import numpy as np
import torch
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from .config import PRIOR_HIGH, PRIOR_LOW
from .models import SummaryMLP
from .summaries import GAMMA_ONLY

VARIANTS = {"fermi_cl": (False, False), "fermi_cl_pdf": (False, True),
            "joint_cl": (True, False), "joint_cl_pdf": (True, True)}       # (galaxies, distribution des pixels)
NAMES = {"fermi_cl": "Fermi seul · C_ℓ", "fermi_cl_pdf": "Fermi seul · C_ℓ + PDF",
         "joint_cl": "Fermi + galaxies · C_ℓ", "joint_cl_pdf": "Fermi + galaxies · C_ℓ + PDF"}


def select_x(data, variant):
    """Vecteur d'entrée d'une variante, à partir d'un fichier de simulations (ou d'un dict)."""
    joint, pdf = VARIANTS[variant]
    cl = np.asarray(data["cl"])
    cl = cl if joint else cl[:, GAMMA_ONLY]
    parts = [cl.reshape(len(cl), -1)]
    if pdf:
        parts.append(np.asarray(data["pdf"]).reshape(len(cl), -1))
    return torch.tensor(np.concatenate(parts, 1), dtype=torch.float32)


def prior(device="cpu"):
    return BoxUniform(torch.tensor(PRIOR_LOW, dtype=torch.float32, device=device),
                      torch.tensor(PRIOR_HIGH, dtype=torch.float32, device=device), device=device)


def train(variant, data, n=None, seed=0, device="cpu", max_epochs=500):
    """Entraîne une variante sur un fichier de simulations ; renvoie un dict prêt pour torch.save."""
    torch.manual_seed(seed)
    theta = torch.tensor(data["theta"], dtype=torch.float32)
    x = select_x(data, variant)
    ok = torch.isfinite(x).all(1)
    theta, x = theta[ok][:n], x[ok][:n]
    density = posterior_nn(model="nsf", hidden_features=64, num_transforms=5,
                           embedding_net=SummaryMLP(x.shape[1]), z_score_x="independent")
    inference = NPE(prior=prior(device), density_estimator=density, device=device)
    inference.append_simulations(theta, x)
    t0 = time.time()
    est = inference.train(training_batch_size=256, learning_rate=5e-4, stop_after_epochs=20,
                          max_num_epochs=max_epochs, show_train_summary=False)
    return {"posterior": inference.build_posterior(est), "variant": variant, "n_train": len(theta),
            "train_time_s": time.time() - t0, "val_loss": inference.summary["validation_loss"],
            "train_loss": inference.summary["training_loss"]}


def load_posterior(path):
    return torch.load(path, weights_only=False)["posterior"]


def log_q(post, theta, x, bs=200):
    """log q(theta_i | x_i) pour chaque paire (densité du flow, en nats)."""
    with torch.no_grad():
        return torch.cat([post.posterior_estimator.log_prob(theta[i:i + bs].unsqueeze(0), condition=x[i:i + bs])[0]
                          for i in range(0, len(theta), bs)]).numpy()


def embedder(post):
    """La compression apprise x -> t (z-score de sbi puis MLP)."""
    net = post.posterior_estimator.embedding_net
    net.eval()

    def f(x, bs=500):
        with torch.no_grad():
            return torch.cat([net(x[i:i + bs]) for i in range(0, len(x), bs)]).numpy()
    return f
