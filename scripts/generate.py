"""
generate.py -- Les simulations de la SBI, en parallèle, par morceaux reprenables.

    python scripts/generate.py --n 10000 --out data/train --workers 16       # theta tirés dans le prior
    python scripts/generate.py --n 1000  --out data/test  --workers 16 --seed 1
    python scripts/generate.py --n 200   --out data/fid        --seed 2 --fixed
    python scripts/generate.py --n 200   --out data/fid_bubble --seed 3 --fixed --fg bubble
    python scripts/generate.py --n 200   --out data/fid_bright --seed 4 --fixed --fg bright_ps

Chaque morceau de --chunk simulations est écrit dans <out>_parts/ dès qu'il est fini : relancer la
même commande reprend où le calcul s'était arrêté. À la fin, tout est réuni dans <out>.npz.
Un processus par cœur, chacun mono-thread (OMP_NUM_THREADS=1 avant tout import).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                       # noqa: E402
import glob                           # noqa: E402
import sys                            # noqa: E402
import time                           # noqa: E402
import warnings                       # noqa: E402
from multiprocessing import Pool      # noqa: E402

import numpy as np                    # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gammasbi.config import PRIOR_HIGH, PRIOR_LOW, THETA_FID   # noqa: E402

_FWD = None


def _init():
    global _FWD
    warnings.filterwarnings("ignore")
    from gammasbi.summaries import Forward
    _FWD = Forward()


def _one(args):
    theta, seed, fg = args
    try:
        return theta, seed, _FWD(theta, seed, fg)
    except Exception as e:                       # une simulation ratée ne doit pas tout arrêter
        print(f"échec theta={np.round(theta, 3)} seed={seed}: {e}", flush=True)
        return theta, seed, None


def merge(out):
    d = [np.load(p) for p in sorted(glob.glob(f"{out}_parts/part_*.npz"))]
    merged = {k: np.concatenate([x[k] for x in d]) for k in ["theta", "cl", "pdf", "aux", "seed"]}
    merged["ell"] = d[0]["ell"]
    np.savez(f"{out}.npz", **merged)
    print(f"{out}.npz : {len(merged['theta'])} simulations")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True, help="ex. data/train (sans extension)")
    ap.add_argument("--workers", type=int, default=max(os.cpu_count() - 2, 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--fixed", action="store_true", help="theta fiduciel pour toutes les simulations")
    ap.add_argument("--fg", default="standard", choices=["standard", "bubble", "bright_ps", "flat"])
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    thetas = (np.tile(THETA_FID, (a.n, 1)) if a.fixed
              else PRIOR_LOW + (PRIOR_HIGH - PRIOR_LOW) * rng.random((a.n, len(PRIOR_LOW))))
    seeds = rng.integers(0, 2 ** 62, a.n)
    os.makedirs(f"{a.out}_parts", exist_ok=True)
    t0, done = time.time(), 0
    with Pool(a.workers, initializer=_init) as pool:
        for c0 in range(0, a.n, a.chunk):
            path = f"{a.out}_parts/part_{c0 // a.chunk:04d}.npz"
            if os.path.exists(path):
                continue
            jobs = [(thetas[i], int(seeds[i]), a.fg) for i in range(c0, min(c0 + a.chunk, a.n))]
            res = [r for r in pool.imap(_one, jobs) if r[2] is not None]
            np.savez(path, theta=np.array([r[0] for r in res]), seed=np.array([r[1] for r in res]),
                     cl=np.array([r[2]["cl"] for r in res]), pdf=np.array([r[2]["pdf"] for r in res]),
                     aux=np.array([r[2]["aux"] for r in res]), ell=res[0][2]["ell"])
            done += len(jobs)
            el = time.time() - t0
            print(f"{min(c0 + a.chunk, a.n)}/{a.n}  ({el / 60:.1f} min, "
                  f"~{el / done * (a.n - c0 - len(jobs)) / 60:.0f} min restantes)", flush=True)
    merge(a.out)


if __name__ == "__main__":
    main()
