import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tslearn.datasets import UCR_UEA_datasets

from softdtw.barycenter import (dba_barycenter, dtw_barycenter_loss, euclidean_mean,
                                softdtw_barycenter, subgradient_barycenter)
from experiments.datasets import BARYCENTERS, FULL, OUT, checkpointed

DATASETS = ["ItalyPowerDemand", "SyntheticControl", "TwoLeadECG", "ECG200",
            "MedicalImages", "CBF", "ECGFiveDays", "Plane", "GunPoint",
            "ArrowHead", "Trace", "Coffee"]
if FULL:
    DATASETS = BARYCENTERS
GAMMAS = [1.0, 0.1, 0.01, 0.001]
N_REPS, N_SERIES, MAX_ITER = 10, 10, 100


def load(name):
    X, y, Xt, yt = UCR_UEA_datasets(use_cache=True).load_dataset(name)
    return np.concatenate([X, Xt]), np.concatenate([y, yt])


def run_dataset(name, seed=0, reps=None):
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
        if reps is not None and rep not in reps:
            continue
        for init_name, init in inits.items():
            methods = [("soft-DTW", g) for g in GAMMAS] + [("DBA", np.nan), ("subgradient", np.nan)]
            for method, gamma in methods:
                t0 = time.perf_counter()
                if method == "soft-DTW":
                    xb = softdtw_barycenter(Y, gamma, init, max_iter=MAX_ITER)
                elif method == "DBA":
                    xb = dba_barycenter(Y, init, max_iter=MAX_ITER)
                else:
                    xb = subgradient_barycenter(Y, init, max_iter=MAX_ITER)
                rows.append(dict(dataset=name, length=Y[0].shape[0], rep=rep, cls=cls,
                                 init=init_name, method=method, gamma=gamma,
                                 loss=dtw_barycenter_loss(xb, Y),
                                 time=time.perf_counter() - t0))
    return rows


def run_job(name, rep):
    part = f"{OUT}/barycenters_parts/{name}_{rep}.csv"
    return checkpointed(part, lambda: run_dataset(name, reps=[rep]))


if __name__ == "__main__":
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
    df.to_csv(f"{OUT}/barycenters.csv", index=False)
    print(df.groupby(["init", "method", "gamma"], dropna=False)["loss"].mean())
