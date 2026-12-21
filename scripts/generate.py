"""
generate.py -- The SBI simulations, in parallel, in resumable chunks.

    python scripts/generate.py --n 10000 --out data/train --workers 16       # theta drawn from the prior
    python scripts/generate.py --n 1000  --out data/test  --workers 16 --seed 1
    python scripts/generate.py --n 200   --out data/fid        --seed 2 --fixed
    python scripts/generate.py --n 200   --out data/fid_bubble --seed 3 --fixed --fg bubble
    python scripts/generate.py --n 200   --out data/fid_bright --seed 4 --fixed --fg bright_ps

Each chunk of --chunk simulations is written to <out>_parts/ as soon as it is finished: rerunning the
same command resumes where the computation stopped. At the end, everything is gathered in <out>.npz.
One process per core, each single-threaded (OMP_NUM_THREADS=1 before any import).
The log goes to the console and to <out>.log.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                       # noqa: E402
import glob                           # noqa: E402
import logging                        # noqa: E402
import time                           # noqa: E402
import warnings                       # noqa: E402
from multiprocessing import Pool      # noqa: E402

import numpy as np                    # noqa: E402

from gammasbi.config import PRIOR_HIGH, PRIOR_LOW, THETA_FID   # noqa: E402
from gammasbi.logging_utils import setup_logging              # noqa: E402

log = logging.getLogger("generate")
_FWD = None


def _init():
    """Builds the Forward of each worker process (initializer of the Pool), and its console log."""
    global _FWD
    warnings.filterwarnings("ignore")
    setup_logging(log.name)                 # a worker is a new interpreter: its log must be set up again
    from gammasbi.summaries import Forward
    _FWD = Forward()


def _one(args):
    """One simulation of args = (theta, seed, fg); returns (theta, seed, summaries), summaries None if it fails."""
    theta, seed, fg = args
    try:
        return theta, seed, _FWD(theta, seed, fg)
    except Exception as e:                       # a failed simulation must not stop everything
        log.warning("failed theta=%s seed=%d: %s", np.round(theta, 3), seed, e)
        return theta, seed, None


def merge(out):
    """Gathers the chunks <out>_parts/part_*.npz into <out>.npz."""
    d = [np.load(p) for p in sorted(glob.glob(f"{out}_parts/part_*.npz"))]
    merged = {k: np.concatenate([x[k] for x in d]) for k in ["theta", "cl", "pdf", "aux", "seed"]}
    merged["ell"] = d[0]["ell"]
    np.savez(f"{out}.npz", **merged)
    log.info("%s.npz: %d simulations", out, len(merged["theta"]))


def main():
    """Command line: draws theta and the seeds, runs the simulations chunk by chunk, then merges them."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True, help="e.g. data/train (without extension)")
    ap.add_argument("--workers", type=int, default=max(os.cpu_count() - 2, 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--fixed", action="store_true", help="fiducial theta for all the simulations")
    ap.add_argument("--fg", default="standard", choices=["standard", "bubble", "bright_ps", "flat"])
    a = ap.parse_args()
    setup_logging(log.name, f"{a.out}.log")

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
            if len(res) < len(jobs):
                log.warning("%d of the %d simulations of this chunk failed", len(jobs) - len(res), len(jobs))
            np.savez(path, theta=np.array([r[0] for r in res]), seed=np.array([r[1] for r in res]),
                     cl=np.array([r[2]["cl"] for r in res]), pdf=np.array([r[2]["pdf"] for r in res]),
                     aux=np.array([r[2]["aux"] for r in res]), ell=res[0][2]["ell"])
            done += len(jobs)
            el = time.time() - t0
            log.info("%d/%d  (%.1f min, ~%.0f min left)", min(c0 + a.chunk, a.n), a.n, el / 60,
                     el / done * (a.n - c0 - len(jobs)) / 60)
    merge(a.out)


if __name__ == "__main__":
    main()
