import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from softdtw.barycenter import dba_barycenter, dtw_barycenter_loss, euclidean_mean, softdtw_barycenter
from softdtw.omega import soft_barycenter
from experiments.datasets import FULL, OUT, checkpointed
from experiments.exp_barycenters import DATASETS, GAMMAS, N_REPS, N_SERIES, MAX_ITER, load

N_HELDOUT = 20
CONFIGS = [
    ("soft-DTW", "dtw", 0.1, 0.0),
    ("soft-DTW", "dtw", 0.01, 0.0),
    ("soft-DTW_omega", "adtw", 0.1, 0.1),
    ("soft-DTW_omega", "adtw", 0.1, 1.0),
    ("soft-DTW_omega", "adtw", 0.01, 0.1),
    ("soft-DTW_omega", "adtw", 0.01, 1.0),
]
EXTRA_CONFIGS = [
    ("soft-DTW_omega", "adtw", 1.0, 0.1),
    ("soft-DTW_omega", "adtw", 1.0, 1.0),
    ("soft-DTW_omega", "adtw", 0.001, 0.1),
    ("soft-DTW_omega", "adtw", 0.001, 1.0),
]
OMEGAS = [0.1, 1.0]
FULL_CONFIGS = ([("soft-DTW", "dtw", g, 0.0) for g in GAMMAS]
                + [("soft-DTW_omega", "adtw", g, w) for g in GAMMAS for w in OMEGAS])


def run_dataset(name, seed=0, extra=False):
    configs = EXTRA_CONFIGS if extra else CONFIGS
    part = f"results/barycenters_omega{'_extra' if extra else ''}_parts/{name}.csv"
    if os.path.exists(part):
        return pd.read_csv(part).to_dict("records")
    warnings.filterwarnings("ignore")
    X, y = load(name)
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(N_REPS):
        cls = rng.choice(np.unique(y))
        members = np.where(y == cls)[0]
        idx = rng.choice(members, min(N_SERIES, len(members)), replace=False)
        Y = [X[i] for i in idx]
        inits = {"random": rng.normal(size=Y[0].shape), "euclidean": euclidean_mean(Y)}
        rest = np.setdiff1d(members, idx)
        held = np.random.default_rng(1000 + rep).choice(rest, min(N_HELDOUT, len(rest)), replace=False)
        Yh = [X[i] for i in held]
        for init_name, init in inits.items():
            runs = list(configs)
            if not extra:
                runs = [("DBA", None, np.nan, np.nan)] + runs
            for label, kind, gamma, omega in runs:
                t0 = time.perf_counter()
                if label == "DBA":
                    xb = dba_barycenter(Y, init, max_iter=MAX_ITER)
                else:
                    xb = soft_barycenter(Y, kind, gamma, init, omega=omega, max_iter=MAX_ITER)
                rows.append(dict(dataset=name, rep=rep, init=init_name, method=label,
                                 gamma=gamma, omega=omega if kind == "adtw" else np.nan,
                                 train_loss=dtw_barycenter_loss(xb, Y),
                                 heldout_loss=dtw_barycenter_loss(xb, Yh) if Yh else np.nan,
                                 time=time.perf_counter() - t0))
    os.makedirs(os.path.dirname(part), exist_ok=True)
    pd.DataFrame(rows).to_csv(part, index=False)
    return rows


def run_rep(name, rep, seed=0):
    warnings.filterwarnings("ignore")
    X, y = load(name)
    rng = np.random.default_rng(seed)

    for r in range(rep + 1):
        cls = rng.choice(np.unique(y))
        members = np.where(y == cls)[0]
        idx = rng.choice(members, min(N_SERIES, len(members)), replace=False)
        Y = [X[i] for i in idx]
        inits = {"random": rng.normal(size=Y[0].shape), "euclidean": euclidean_mean(Y)}

    rest = np.setdiff1d(members, idx)
    held = np.random.default_rng(1000 + rep).choice(rest, min(N_HELDOUT, len(rest)), replace=False)
    Yh = [X[i] for i in held]
    rows = []

    for init_name, init in inits.items():
        runs = [("DBA", "dba", np.nan, np.nan)] + FULL_CONFIGS
        for label, kind, gamma, omega in runs:
            t0 = time.perf_counter()
            if kind == "dba":
                xb = dba_barycenter(Y, init, max_iter=MAX_ITER)
            elif kind == "dtw":
                xb = softdtw_barycenter(Y, gamma, init, max_iter=MAX_ITER)
            else:
                xb = soft_barycenter(Y, "adtw", gamma, init, omega=omega, max_iter=MAX_ITER)
            rows.append(dict(dataset=name, length=Y[0].shape[0], rep=rep, cls=cls, init=init_name,
                             method=label, gamma=gamma, omega=omega if kind == "adtw" else np.nan,
                             train_loss=dtw_barycenter_loss(xb, Y),
                             heldout_loss=dtw_barycenter_loss(xb, Yh) if Yh else np.nan,
                             time=time.perf_counter() - t0))

    return rows


def run_job(name, rep):
    part = f"{OUT}/barycenters_omega_parts/{name}_{rep}.csv"
    return checkpointed(part, lambda: run_rep(name, rep))


if __name__ == "__main__" and FULL:
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4

    length = {}
    for d in DATASETS:
        X, _ = load(d)
        length[d] = X.shape[1]

    jobs = []
    for d in sorted(DATASETS, key=lambda d: -length[d]):
        for r in range(N_REPS):
            jobs.append((d, r))

    out = Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_job)(d, r) for d, r in jobs)
    rows = []
    for part_rows in out:
        rows.extend(part_rows)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/barycenters_omega.csv", index=False)
    print(df.groupby(["init", "method", "gamma", "omega"], dropna=False)[["train_loss", "heldout_loss"]].mean())

elif __name__ == "__main__":
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    extra = len(sys.argv) > 2 and sys.argv[2] == "extra"
    out = Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_dataset)(d, extra=extra) for d in DATASETS)
    df = pd.DataFrame([r for rows in out for r in rows])
    df.to_csv(f"results/barycenters_omega{'_extra' if extra else ''}.csv", index=False)
    print(df.groupby(["init", "method", "gamma", "omega"], dropna=False)[["train_loss", "heldout_loss"]].mean())
