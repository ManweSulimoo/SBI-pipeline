"""
train.py -- Entraîne les posteriors NPE.

    python scripts/train.py --variant all          # ou fermi_cl, fermi_cl_pdf, joint_cl, joint_cl_pdf

Sur CPU par défaut : pour un MLP de cette taille, le GPU (MPS) n'accélère pas et sbi y est moins éprouvé.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gammasbi.inference import VARIANTS, train   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="all", choices=list(VARIANTS) + ["all"])
    ap.add_argument("--data", default="data/train.npz")
    ap.add_argument("--n", type=int, default=None, help="n'utiliser que les n premières simulations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    os.makedirs(a.out, exist_ok=True)
    data = np.load(a.data)
    for v in (VARIANTS if a.variant == "all" else [a.variant]):
        r = train(v, data, a.n, a.seed, a.device)
        torch.save(r, f"{a.out}/posterior_{v}.pt")
        print(f"[{v}] {r['n_train']} simulations, {len(r['val_loss'])} époques, {r['train_time_s']:.0f} s, "
              f"meilleure perte de validation {min(r['val_loss']):.3f}", flush=True)


if __name__ == "__main__":
    main()
