import os
import sys
import time
import warnings

import numba
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from tslearn.datasets import UCR_UEA_datasets

from softdtw.clustering import nearest_centroid_fit, nearest_centroid_predict, pairwise_sdtw
from experiments.datasets import CLASSIFICATION, FULL, OUT, checkpointed

DATASETS = ["ItalyPowerDemand", "SyntheticControl", "TwoLeadECG", "ECG200",
            "CBF", "ECGFiveDays", "GunPoint", "Plane", "ArrowHead", "Coffee",
            "Trace", "MedicalImages"]
if FULL:
    DATASETS = CLASSIFICATION
GAMMAS = np.logspace(-3, 1, 15)
SPLITS = [0, 1, 2]


def load_all(name):
    X, y, Xt, yt = UCR_UEA_datasets(use_cache=True).load_dataset(name)
    return np.concatenate([X, Xt]).astype(np.float64), np.concatenate([y, yt])


def split(y, seed):
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, train_size=0.5, stratify=y, random_state=seed)
    try:
        va, te = train_test_split(rest, train_size=0.5, stratify=y[rest], random_state=seed)
    except ValueError:
        va, te = train_test_split(rest, train_size=0.5, random_state=seed)
    return tr, va, te


def accuracy(pred, truth):
    return float(np.mean(pred == truth))


def run_gamma(name, seed, g):
    X, y = load_all(name)
    tr, va, te = split(y, seed)
    classes, C = nearest_centroid_fit(X[tr], y[tr], "soft-DTW", gamma=g)
    val_acc = accuracy(nearest_centroid_predict(X[va], classes, C, g), y[va])
    test_acc = accuracy(nearest_centroid_predict(X[te], classes, C, g), y[te])
    return [dict(method="soft-DTW", gamma=g, val_acc=val_acc, acc=test_acc, dataset=name, split=seed)]


def run_baselines(name, seed):
    X, y = load_all(name)
    tr, va, te = split(y, seed)
    rows = []

    classes, C = nearest_centroid_fit(X[tr], y[tr], "DBA")
    pred = nearest_centroid_predict(X[te], classes, C, 0.0)
    rows.append(dict(method="DBA", gamma=np.nan, acc=accuracy(pred, y[te])))

    classes, C = nearest_centroid_fit(X[tr], y[tr], "euclidean")
    dist = ((X[te][:, None] - C[None]) ** 2).sum((2, 3))
    pred = classes[dist.argmin(1)]
    rows.append(dict(method="Euclidean NC", gamma=np.nan, acc=accuracy(pred, y[te])))

    if not FULL:
        D = pairwise_sdtw(X[te], X[tr], 0.0)
        pred = y[tr][D.argmin(1)]
        rows.append(dict(method="1-NN DTW", gamma=np.nan, acc=accuracy(pred, y[te])))
    for r in rows:
        r.update(dataset=name, split=seed)
    return rows


def job(kind, name, seed, g, n_threads):
    warnings.filterwarnings("ignore")
    numba.set_num_threads(n_threads)
    if kind == "gamma":
        part = f"{OUT}/classification_parts/{name}_{seed}_gamma{g:.6g}.csv"
        return checkpointed(part, lambda: timed(run_gamma, name, seed, g))
    part = f"{OUT}/classification_parts/{name}_{seed}_baselines.csv"
    return checkpointed(part, lambda: timed(run_baselines, name, seed))


def timed(fn, *args):
    t0 = time.perf_counter()
    rows = fn(*args)
    for r in rows:
        r["time"] = (time.perf_counter() - t0) / len(rows)
    return rows


def select_gamma(df):
    soft = df[df.method == "soft-DTW"].sort_values("gamma")
    best = soft.loc[soft.groupby(["dataset", "split"]).val_acc.idxmax()]
    return pd.concat([best, df[df.method != "soft-DTW"]])[["method", "gamma", "acc", "dataset", "split"]]


if __name__ == "__main__":
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n_threads = 1 if n_jobs > 1 else (os.cpu_count() or 1)
    cost = {}
    for d in DATASETS:
        X, _ = load_all(d)
        cost[d] = X.shape[0] * X.shape[1] ** 2
    kinds = [("gamma", g) for g in GAMMAS] + [("baselines", np.nan)]
    ordered = sorted(DATASETS, key=lambda d: -cost[d])

    jobs = []
    for s in SPLITS:
        for i in range(0, len(ordered), 2):
            for kind, g in kinds:
                for d in ordered[i:i + 2]:
                    jobs.append((kind, d, s, g))

    out = Parallel(n_jobs=n_jobs, verbose=10)(delayed(job)(kind, d, s, g, n_threads) for kind, d, s, g in jobs)
    rows = []
    for part_rows in out:
        rows.extend(part_rows)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/classification_all_gammas.csv", index=False)
    df = select_gamma(df)
    df.to_csv(f"{OUT}/classification.csv", index=False)
    print(df.groupby(["dataset", "method"])["acc"].mean().unstack())
