"""
inference.py -- NPE (sbi library): an MLP compresses the summaries into 16 numbers, a Neural
Spline Flow models p(theta | these 16 numbers); both are trained together by maximising
log q(theta | x), which maximises a bound on the mutual information I(theta ; t(x)) (VMIM).

Four variants, same network, only the input changes:
    fermi_cl      : Fermi alone, 10 gamma x gamma spectra                     -> 160 numbers
    fermi_cl_pdf  : + pixel distribution of the gamma maps (6 quantiles x 4 bands) -> 184
    joint_cl      : Fermi + galaxies, 21 spectra                              -> 336
    joint_cl_pdf  : + pixel distribution of the gamma maps                    -> 360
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
            "joint_cl": (True, False), "joint_cl_pdf": (True, True)}       # (galaxies, pixel distribution)
NAMES = {"fermi_cl": "Fermi only · C_ℓ", "fermi_cl_pdf": "Fermi only · C_ℓ + PDF",
         "joint_cl": "Fermi + galaxies · C_ℓ", "joint_cl_pdf": "Fermi + galaxies · C_ℓ + PDF"}


def select_x(data, variant):
    """Input vector of a variant, from a file of simulations (or a dict).

    Args:
        data (NpzFile or dict): simulations, with "cl" (N, 21, n_ell) and "pdf" (N, NB, 6).
        variant (str): one of VARIANTS: "fermi_cl", "fermi_cl_pdf", "joint_cl" or "joint_cl_pdf".

    Returns:
        torch.Tensor: float32, shape (N, n_x): the flattened spectra (the 10 gamma x gamma ones only for
        the "fermi" variants), followed by the pixel distribution for the "_pdf" variants.
    """
    joint, pdf = VARIANTS[variant]
    cl = np.asarray(data["cl"])
    cl = cl if joint else cl[:, GAMMA_ONLY]
    parts = [cl.reshape(len(cl), -1)]
    if pdf:
        parts.append(np.asarray(data["pdf"]).reshape(len(cl), -1))
    return torch.tensor(np.concatenate(parts, 1), dtype=torch.float32)


def prior(device="cpu"):
    """Uniform prior on theta between PRIOR_LOW and PRIOR_HIGH (sbi BoxUniform), on device."""
    return BoxUniform(torch.tensor(PRIOR_LOW, dtype=torch.float32, device=device),
                      torch.tensor(PRIOR_HIGH, dtype=torch.float32, device=device), device=device)


def train(variant, data, n=None, seed=0, device="cpu", max_epochs=500):
    """Trains a variant on a file of simulations; returns a dict ready for torch.save.

    The simulations whose summaries are not all finite are left out.

    Args:
        variant (str): one of VARIANTS.
        data (NpzFile or dict): simulations, with "theta" (N, 6), "cl" and "pdf".
        n (int or None): number of simulations used (the first n finite ones); None: all of them.
        seed (int): torch seed (initialisation of the networks, validation split, batches).
        device (str): torch device, e.g. "cpu" or "cuda".
        max_epochs (int): largest number of epochs; training stops earlier, after 20 epochs without
            improvement of the validation loss.

    Returns:
        dict: "posterior" (sbi DirectPosterior), "variant", "n_train", "train_time_s", and the losses
        per epoch "val_loss" and "train_loss" (lists).
    """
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
    """Posterior saved by scripts/train.py.

    Args:
        path (str or Path): file written by torch.save (the dict returned by train).

    Returns:
        DirectPosterior: the sbi posterior.
    """
    return torch.load(path, weights_only=False)["posterior"]


def log_q(post, theta, x, bs=200):
    """log q(theta_i | x_i) for each pair (density of the flow, in nats).

    Args:
        post (DirectPosterior): trained posterior.
        theta (torch.Tensor): parameters, shape (N, 6).
        x (torch.Tensor): summaries of the variant of post (select_x), shape (N, n_x).
        bs (int): batch size.

    Returns:
        np.ndarray: log q(theta_i | x_i), shape (N,).
    """
    with torch.no_grad():
        return torch.cat([post.posterior_estimator.log_prob(theta[i:i + bs].unsqueeze(0), condition=x[i:i + bs])[0]
                          for i in range(0, len(theta), bs)]).numpy()


def embedder(post):
    """The learned compression x -> t (sbi z-score then MLP).

    Args:
        post (DirectPosterior): trained posterior.

    Returns:
        callable: f(x, bs=500), which gives the latent vectors t (np.ndarray (N, 16)) of the summaries x
        (torch.Tensor (N, n_x), as given by select_x), computed by batches of bs.
    """
    net = post.posterior_estimator.embedding_net
    net.eval()

    def f(x, bs=500):
        """Latent vectors (N, 16) of the summaries x (N, n_x), by batches of bs."""
        with torch.no_grad():
            return torch.cat([net(x[i:i + bs]) for i in range(0, len(x), bs)]).numpy()
    return f
