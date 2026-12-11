import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from softdtw.omega import soft_barycenter, pairwise_adtw
from experiments.datasets import FULL, OUT, checkpointed
from experiments.exp_classification import DATASETS, GAMMAS, SPLITS, load_all, split

OMEGAS = [0.1, 1.0]
GAMMAS_FULL = GAMMAS[[0, 4, 7, 10, 14]]


def fit(X, y, gamma, omega, max_iter=100):
    classes = np.unique(y)
    C = []
    for c in classes:
        members = X[y == c]
        init = members.mean(0)
        C.append(soft_barycenter(list(members), "adtw", gamma, init, omega=omega, max_iter=max_iter))
    return classes, np.array(C).reshape(len(classes), *X.shape[1:])


def predict(X, classes, C, gamma, omega):
    return classes[pairwise_adtw(X, C, gamma, omega).argmin(1)]


def accuracy(pred, truth):
    return float(np.mean(pred == truth))


def run(name, seed):
    part = f"results/classification_omega_parts/{name}_{seed}.csv"

    if os.path.exists(part):
        return pd.read_csv(part).to_dict("records")

    warnings.filterwarnings("ignore")
    X, y = load_all(name)
    tr, va, te = split(y, seed)
    best_acc = -1

    for g in GAMMAS:
        for w in OMEGAS:
            classes, C = fit(X[tr], y[tr], g, w)
            a = accuracy(predict(X[va], classes, C, g, w), y[va])
            if a > best_acc:
                best_acc, best_g, best_w, best_classes, best_C = a, g, w, classes, C

    test_acc = accuracy(predict(X[te], best_classes, best_C, best_g, best_w), y[te])
    rows = [dict(method="soft-DTW_omega", gamma=best_g, omega=best_w, acc=test_acc,
                 dataset=name, split=seed)]
    os.makedirs(os.path.dirname(part), exist_ok=True)
    pd.DataFrame(rows).to_csv(part, index=False)
    return rows


def run_pair(name, seed, g, w):
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    X, y = load_all(name)
    tr, va, te = split(y, seed)
    classes, C = fit(X[tr], y[tr], g, w)
    val_acc = accuracy(predict(X[va], classes, C, g, w), y[va])
    test_acc = accuracy(predict(X[te], classes, C, g, w), y[te])
    return [dict(method="soft-DTW_omega", gamma=g, omega=w, val_acc=val_acc, acc=test_acc,
                 dataset=name, split=seed, time=time.perf_counter() - t0)]


def run_job(name, seed, g, w):
    part = f"{OUT}/classification_omega_parts/{name}_{seed}_gamma{g:.6g}_omega{w:g}.csv"
    return checkpointed(part, lambda: run_pair(name, seed, g, w))


def select_pair(df):
    df = df.sort_values(["gamma", "omega"])
    return df.loc[df.groupby(["dataset", "split"]).val_acc.idxmax()]


if __name__ == "__main__" and FULL:
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    cost = {}

    for d in DATASETS:
        X, _ = load_all(d)
        cost[d] = X.shape[0] * X.shape[1] ** 2

    pairs = [(g, w) for g in GAMMAS_FULL for w in OMEGAS]
    ordered = sorted(DATASETS, key=lambda d: -cost[d])

    jobs = []
    for s in SPLITS:
        for i in range(0, len(ordered), 2):
            for g, w in pairs:
                for d in ordered[i:i + 2]:
                    jobs.append((d, s, g, w))

    out = Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_job)(d, s, g, w) for d, s, g, w in jobs)
    rows = []
    for part_rows in out:
        rows.extend(part_rows)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/classification_omega_all.csv", index=False)
    best = select_pair(df)
    best.to_csv(f"{OUT}/classification_omega.csv", index=False)
    print(best.groupby("dataset")[["acc", "gamma", "omega"]].mean())

elif __name__ == "__main__":
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    out = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(run)(d, s) for d in DATASETS for s in SPLITS)
    df = pd.DataFrame([r for rows in out for r in rows])
    df.to_csv("results/classification_omega.csv", index=False)
    print(df.groupby("dataset")[["acc", "gamma", "omega"]].mean())
