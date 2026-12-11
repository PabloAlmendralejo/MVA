import copy
import os
import sys
import warnings

import numpy as np
import pandas as pd

from softdtw.torch_sdtw import SoftDTWLoss
from experiments.datasets import FULL
from experiments.exp_forecast import (DATASETS, GAMMAS, euclidean_loss, evaluate, first_examples, load,
                                      merge_examples, mlp, run_all, train)

GAMMA = 0.01
LOSSES = {
    "soft-DTW": 0.0,
    "soft-DTW_omega 0.1": 0.1,
    "soft-DTW_omega 1": 1.0,
}
OMEGAS = [0.1, 1.0]


def timing_errors(P, T):
    h = T.shape[1]
    tmax = np.abs(P.argmax(1) - T.argmax(1)).mean() / h * 100
    tmin = np.abs(P.argmin(1) - T.argmin(1)).mean() / h * 100
    return float(tmax), float(tmin)


def run(name):
    Xin, Xout, Tin, Tout = load(name)
    T = Tout.numpy()
    rows, preds = [], {}

    def record(label, init, model):
        e, d, P = evaluate(model, Tin, Tout)
        tmax, tmin = timing_errors(P, T)
        rows.append(dict(dataset=name, init=init, model=label, euclid=e, dtw=d,
                         t_max_err=tmax, t_min_err=tmin))
        return P

    base = train(mlp(Xin.shape[1], Xout.shape[1]), euclidean_loss, Xin, Xout)
    preds["Euclidean"] = record("Euclidean", "random", base)
    record("Euclidean", "euclidean", base)

    for label, omega in LOSSES.items():
        for init in ("random", "euclidean"):
            if init == "random":
                model = mlp(Xin.shape[1], Xout.shape[1])
            else:
                model = copy.deepcopy(base)
            model = train(model, SoftDTWLoss(GAMMA, omega=omega), Xin, Xout)
            P = record(label, init, model)
            if init == "random":
                preds[label] = P

    return rows, preds, Tin.numpy(), T


def run_full(name):
    Xin, Xout, Tin, Tout = load(name)
    T = Tout.numpy()
    rows, preds = [], {}

    def record(label, gamma, omega, init, model):
        e, d, P = evaluate(model, Tin, Tout)
        tmax, tmin = timing_errors(P, T)
        rows.append(dict(dataset=name, init=init, model=label, gamma=gamma, omega=omega,
                         euclid=e, dtw=d, t_max_err=tmax, t_min_err=tmin))
        return P

    base = train(mlp(Xin.shape[1], Xout.shape[1]), euclidean_loss, Xin, Xout)
    preds["Euclidean"] = record("Euclidean", np.nan, np.nan, "random", base)
    record("Euclidean", np.nan, np.nan, "euclidean", base)

    losses = [("soft-DTW", 0.0)]
    for w in OMEGAS:
        losses.append(("soft-DTW_omega", w))

    for gamma in GAMMAS:
        for label, omega in losses:
            for init in ("random", "euclidean"):
                if init == "random":
                    model = mlp(Xin.shape[1], Xout.shape[1])
                else:
                    model = copy.deepcopy(base)
                model = train(model, SoftDTWLoss(gamma, omega=omega), Xin, Xout)
                saved_omega = omega if omega > 0 else np.nan
                P = record(label, gamma, saved_omega, init, model)
                if init == "random":
                    preds[f"{label} {gamma} {omega}"] = P

    return rows, preds, Tin.numpy(), T


if __name__ == "__main__" and FULL:
    warnings.filterwarnings("ignore")
    run_all(int(sys.argv[1]) if len(sys.argv) > 1 else 1, run_full, "forecast_omega")

elif __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.makedirs("results/forecast_omega_parts", exist_ok=True)
    for name in DATASETS:
        part = f"results/forecast_omega_parts/{name}"
        if os.path.exists(part + ".csv"):
            continue
        rows, preds, Tin, Tout = run(name)
        np.savez(part + ".npz", **first_examples(Tin, Tout, preds))
        pd.DataFrame(rows).to_csv(part + ".csv", index=False)
        print(name, "done", flush=True)
    parts = [pd.read_csv(f"results/forecast_omega_parts/{d}.csv") for d in DATASETS]
    pd.concat(parts).to_csv("results/forecast_omega.csv", index=False)
    np.savez("results/forecast_omega_examples.npz", **merge_examples("results/forecast_omega_parts", DATASETS))
