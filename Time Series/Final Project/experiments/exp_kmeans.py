import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from tslearn.datasets import UCR_UEA_datasets

from softdtw.clustering import dtw_kmeans, kmeans_energy
from experiments.datasets import FULL, KMEANS_EUCLIDEAN, KMEANS_RANDOM, OUT, checkpointed

DATASETS = ["ItalyPowerDemand", "TwoLeadECG", "ECG200", "CBF", "ECGFiveDays",
            "GunPoint", "Plane", "ArrowHead", "Coffee", "Trace"]
GAMMAS = [1.0, 0.1, 0.01, 0.001]
N_MAX, SEEDS = 100, [0, 1, 2]
DATASETS_RANDOM = DATASETS_EUCLIDEAN = DATASETS
CONFIGS = [("soft-DTW", g) for g in GAMMAS] + [("DBA", None), ("subgradient", None)]

if FULL:
    N_MAX, SEEDS = None, [0]
    DATASETS_RANDOM, DATASETS_EUCLIDEAN = KMEANS_RANDOM, KMEANS_EUCLIDEAN


def load_train(name):
    X, y, _, _ = UCR_UEA_datasets(use_cache=True).load_dataset(name)
    if N_MAX is not None and len(X) > N_MAX:
        idx = np.random.default_rng(0).choice(len(X), N_MAX, replace=False)
        X, y = X[idx], y[idx]
    return X.astype(np.float64), y


def euclidean_kmeans_init(X, k, seed):
    km = KMeans(k, n_init=10, random_state=seed).fit(X.reshape(len(X), -1))
    return km.cluster_centers_.reshape(k, *X.shape[1:])


def run(name, init_name, seed, method, gamma):
    warnings.filterwarnings("ignore")
    X, y = load_train(name)
    k = len(np.unique(y))
    rng = np.random.default_rng(seed)

    if init_name == "random":
        init = X[rng.choice(len(X), k, replace=False)]
    else:
        init = euclidean_kmeans_init(X, k, seed)

    t0 = time.perf_counter()
    C, _ = dtw_kmeans(X, k, method, init, gamma=gamma)

    return [dict(dataset=name, init=init_name, seed=seed, method=method,
                 gamma=gamma, energy=kmeans_energy(X, C), time=time.perf_counter() - t0)]


def run_job(name, init_name, seed, method, gamma):
    part = f"{OUT}/kmeans_parts/{name}_{init_name}_{seed}_{method}_{gamma}.csv"
    return checkpointed(part, lambda: run(name, init_name, seed, method, gamma))


if __name__ == "__main__":
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    size = {}

    for d in sorted(set(DATASETS_RANDOM) | set(DATASETS_EUCLIDEAN)):
        X, _ = load_train(d)
        size[d] = X.shape[0] * X.shape[1] ** 2

    starts = []
    for d in DATASETS_RANDOM:
        for s in SEEDS:
            starts.append((d, "random", s))
    for d in DATASETS_EUCLIDEAN:
        starts.append((d, "euclidean", 0))

    jobs = []
    for d, i, s in starts:
        for m, g in CONFIGS:
            jobs.append((d, i, s, m, g))
    jobs.sort(key=lambda job: -size[job[0]])

    out = Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_job)(*job) for job in jobs)
    rows = []
    for part_rows in out:
        rows.extend(part_rows)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/kmeans.csv", index=False)
    print(df.groupby(["init", "method", "gamma"], dropna=False)["energy"].mean())
