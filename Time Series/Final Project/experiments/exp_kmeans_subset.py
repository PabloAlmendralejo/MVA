import os

os.environ.setdefault("SOFTDTW_FULL", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from softdtw.clustering import dtw_kmeans, kmeans_energy
from experiments.datasets import KMEANS_RANDOM, OUT, checkpointed
from experiments.exp_kmeans import GAMMAS, euclidean_kmeans_init, load_train

DATASETS = [
    "SonyAIBORobotSurface1", "SonyAIBORobotSurface2", "MoteStrain", "TwoLeadECG", "ECGFiveDays",
    "CBF", "GunPoint", "ECG200", "DiatomSizeReduction", "SyntheticControl", "Coffee", "ArrowHead",
    "FaceFour", "Wine", "ShapeletSim", "BeetleFly", "BirdChicken", "MiddlePhalanxTW",
    "DistalPhalanxOutlineAgeGroup", "DistalPhalanxTW", "ProximalPhalanxTW",
    "MiddlePhalanxOutlineAgeGroup", "FacesUCR", "Beef", "MedicalImages",
    "MiddlePhalanxOutlineCorrect", "DistalPhalanxOutlineCorrect", "Trace", "ECG5000", "FaceAll",
    "Car", "Adiac", "ChlorineConcentration", "Ham", "WordSynonyms", "TwoPatterns", "Fish",
    "FiftyWords", "CricketX", "CricketZ", "CricketY",
]
assert set(DATASETS) <= set(KMEANS_RANDOM) and len(set(DATASETS)) == len(DATASETS) == 41
INITS = [("random", 0), ("euclidean", 0)]
OMEGAS = [0.1, 1.0]
CONFIGS = ([("soft-DTW", g, 0.0) for g in GAMMAS] + [("DBA", None, 0.0), ("subgradient", None, 0.0)]
           + [("soft-DTW_omega", g, w) for g in GAMMAS for w in OMEGAS])
RATE = {("soft-DTW", 1.0): 2.0, ("soft-DTW", 0.1): 3.1, ("soft-DTW", 0.01): 4.7,
        ("soft-DTW", 0.001): 11.0, ("DBA", None): 0.9, ("subgradient", None): 2.5}


def part(d, init, seed, method, gamma, omega):
    if method == "soft-DTW_omega":
        return f"{OUT}/kmeans_omega_parts/{d}_{init}_{seed}_gamma{gamma:g}_omega{omega:g}.csv"
    return f"{OUT}/kmeans_parts/{d}_{init}_{seed}_{method}_{gamma}.csv"


def run(name, init_name, seed, method, gamma, omega):
    warnings.filterwarnings("ignore")
    X, y = load_train(name)
    k = len(np.unique(y))
    rng = np.random.default_rng(seed)
    if init_name == "random":
        init = X[rng.choice(len(X), k, replace=False)]
    else:
        init = euclidean_kmeans_init(X, k, seed)
    t0 = time.perf_counter()
    C, labels = dtw_kmeans(X, k, method, init, gamma=gamma, omega=omega)
    elapsed = time.perf_counter() - t0
    return [dict(dataset=name, init=init_name, seed=seed, method=method, gamma=gamma,
                 omega=omega if method == "soft-DTW_omega" else np.nan,
                 energy=kmeans_energy(X, C), ari=adjusted_rand_score(y, labels),
                 nmi=normalized_mutual_info_score(y, labels), time=elapsed)]


def expected_rate(method, gamma, omega):
    if (method, gamma) in RATE:
        return RATE[(method, gamma)]
    if omega == 0.1:
        return 3.0
    return 2.2


def run_job(name, init_name, seed, method, gamma, omega):
    return checkpointed(part(name, init_name, seed, method, gamma, omega),
                        lambda: run(name, init_name, seed, method, gamma, omega))


if __name__ == "__main__":
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    size = {}

    for d in DATASETS:
        X, _ = load_train(d)
        size[d] = X.shape[0] ** 1.3 * X.shape[1] ** 2

    jobs = []
    for d in DATASETS:
        for i, s in INITS:
            for m, g, w in CONFIGS:
                jobs.append((d, i, s, m, g, w))
    jobs.sort(key=lambda job: -size[job[0]] * expected_rate(job[3], job[4], job[5]))

    out = Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_job)(*job) for job in jobs)
    rows = []
    for part_rows in out:
        rows.extend(part_rows)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/kmeans_subset.csv", index=False)
    print(df.groupby(["init", "method", "gamma", "omega"], dropna=False)[["energy", "ari"]].mean())
