"""
train.py -- Trains the NPE posteriors.

    python scripts/train.py --variant all          # or fermi_cl, fermi_cl_pdf, joint_cl, joint_cl_pdf

On CPU by default: for an MLP of this size, the GPU (MPS) brings no speed-up and sbi is less tested on it.
The log goes to the console and to <out>/train.log.
"""
import argparse
import logging
import os

import numpy as np
import torch

from gammasbi.inference import VARIANTS, train
from gammasbi.logging_utils import setup_logging

log = logging.getLogger("train")


def main():
    """Command line: trains the chosen variants and saves each one to <out>/posterior_<variant>.pt."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="all", choices=list(VARIANTS) + ["all"])
    ap.add_argument("--data", default="data/train.npz")
    ap.add_argument("--n", type=int, default=None, help="use only the first n simulations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    os.makedirs(a.out, exist_ok=True)
    setup_logging(log.name, f"{a.out}/train.log")
    data = np.load(a.data)
    for v in (VARIANTS if a.variant == "all" else [a.variant]):
        r = train(v, data, a.n, a.seed, a.device)
        torch.save(r, f"{a.out}/posterior_{v}.pt")
        log.info("[%s] %d simulations, %d epochs, %.0f s, best validation loss %.3f",
                 v, r["n_train"], len(r["val_loss"]), r["train_time_s"], min(r["val_loss"]))


if __name__ == "__main__":
    main()
