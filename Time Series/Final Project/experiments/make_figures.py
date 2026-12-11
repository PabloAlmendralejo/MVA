"""Qualitative figures of the paper, reproduced (appendix of the report).

  figures/barycenters_ECG200.png  (paper Fig. 5): soft-DTW (gamma = 1, 0.01), soft-DTW_omega,
                                  DBA and subgradient barycenters of 10 ECG200 series, random init
  figures/interpolation_GunPoint.png (paper Fig. 4): weighted barycenters of two
                                  GunPoint series, Euclidean vs soft-DTW vs soft-DTW_omega (gamma = 1)
  figures/kmeans_CBF.png          (paper Fig. 6): k-means on CBF, soft-DTW and
                                  soft-DTW_omega (gamma = 1) vs DBA
  figures/prior_zero_cost.png     expected alignment E with zero costs: the
                                  data-independent prior of soft-DTW vs soft-DTW_omega
  figures/nearest_centroid_full.png  (paper Fig. 7): soft-DTW vs DBA centroids on the 79 datasets
  figures/data_alignment(_euclidean).png  slides: DTW / Euclidean matching on CBF and GunPoint
Usage:  python -m experiments.make_figures
"""

import sys
import warnings
from contextlib import contextmanager

import matplotlib

if "ipykernel" not in sys.modules:  # imported from the notebook: keep its inline backend
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tslearn.datasets import UCR_UEA_datasets

from softdtw.barycenter import dba_barycenter, softdtw_barycenter, subgradient_barycenter
from softdtw.clustering import dtw_kmeans
from softdtw.omega import soft_barycenter
from softdtw.softdp import edge_costs, soft_dp

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 9})


@contextmanager
def seaborn_style(font_scale=1.0):
    """Style of the time-series figures: white background, light grid, black frame.
    Also usable as a decorator; the style is undone afterwards (the heatmaps keep the default)."""
    import seaborn as sns
    with plt.rc_context():
        sns.set_theme(style="whitegrid", font_scale=font_scale,
                      rc={"grid.color": "0.93", "axes.edgecolor": "black"})
        yield


def load(name):
    X, y, Xt, yt = UCR_UEA_datasets(use_cache=True).load_dataset(name)
    return X.astype(np.float64), y


@seaborn_style(font_scale=0.8)
def barycenters_figure(keep=None, out="figures/barycenters_ECG200.png"):
    """keep: titles of the panels to draw (all five by default)."""
    X, y = load("ECG200")
    rng = np.random.default_rng(0)
    Y = list(X[rng.choice(np.where(y == np.unique(y)[0])[0], 10, replace=False)])
    init = rng.normal(size=Y[0].shape)
    methods = {"soft-DTW, $\\gamma=1$": lambda: softdtw_barycenter(Y, 1.0, init),
               "soft-DTW, $\\gamma=0.01$": lambda: softdtw_barycenter(Y, 0.01, init),
               "soft-DTW$_\\omega$, $\\gamma=\\omega=0.1$":
                   lambda: soft_barycenter(Y, "adtw", 0.1, init, omega=0.1).reshape(init.shape),
               "DBA": lambda: dba_barycenter(Y, init),
               "subgradient": lambda: subgradient_barycenter(Y, init)}
    if keep is not None:
        methods = {k: methods[k] for k in keep}
    fig, axes = plt.subplots(1, len(methods), figsize=(2.8 * len(methods), 2.4), sharey=True)
    for ax, (title, fn) in zip(axes, methods.items()):
        for s in Y:
            ax.plot(s[:, 0], color="0.75", lw=0.7)
        ax.plot(fn()[:, 0], color="C3", lw=1.8)
        ax.set_title(title)
        ax.set_xlabel("time step")
    axes[0].set_ylabel("value (z-normalised)")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def barycenters_slides_figure():
    """Slides version: soft-DTW (gamma = 1, 0.01) and DBA only."""
    barycenters_figure(keep=["soft-DTW, $\\gamma=1$", "soft-DTW, $\\gamma=0.01$", "DBA"],
                       out="figures/barycenters_ECG200_slides.png")


@seaborn_style(font_scale=0.8)
def interpolation_figure():
    X, _ = load("GunPoint")
    a, b = X[29], X[25]  # one series of each class, 26 time steps apart: the interpolations differ clearly
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.6), sharey=True)
    for ax, title in zip(axes, ["Euclidean", "soft-DTW, $\\gamma=1$",
                                "soft-DTW$_\\omega$, $\\gamma=\\omega=1$"]):
        ax.plot(a[:, 0], color="C3", lw=1.5)
        ax.plot(b[:, 0], color="C0", lw=1.5)
        for w in (0.25, 0.5, 0.75):
            if title == "Euclidean":
                z = w * a + (1 - w) * b
            elif title.startswith("soft-DTW,"):
                z = softdtw_barycenter([a, b], 1.0, w * a + (1 - w) * b, weights=[w, 1 - w])
            else:
                z = soft_barycenter([a, b], "adtw", 1.0, w * a + (1 - w) * b, omega=1.0,
                                      weights=[w, 1 - w]).reshape(a.shape)
            ax.plot(z[:, 0], color="0.3", lw=1, ls="--")
        ax.set_title(title)
        ax.set_xlabel("time step")
    axes[0].set_ylabel("value (z-normalised)")
    plt.tight_layout()
    plt.savefig("figures/interpolation_GunPoint.png", dpi=200)
    plt.close()


@seaborn_style(font_scale=0.8)
def kmeans_figure():
    X, y = load("CBF")
    k = len(np.unique(y))
    init = X[np.random.default_rng(0).choice(len(X), k, replace=False)]
    fig, axes = plt.subplots(3, k, figsize=(10, 6), sharey=True)
    for row, (title, method, gamma, omega) in enumerate([
            ("soft-DTW, $\\gamma=1$", "soft-DTW", 1.0, 0.0),
            ("soft-DTW$_\\omega$, $\\gamma=\\omega=1$", "soft-DTW_omega", 1.0, 1.0),
            ("DBA", "DBA", None, 0.0)]):
        C, labels = dtw_kmeans(X, k, method, init, gamma=gamma, omega=omega)
        for j in range(k):
            ax = axes[row, j]
            for s in X[labels == j]:
                ax.plot(s[:, 0], color="0.75", lw=0.6)
            ax.plot(C[j][:, 0], color="C3", lw=1.8)
            ax.set_title(f"{title}, cluster {j + 1}")
    for ax in axes[-1]:
        ax.set_xlabel("time step")
    for ax in axes[:, 0]:
        ax.set_ylabel("value (z-normalised)")
    plt.tight_layout()
    plt.savefig("figures/kmeans_CBF.png", dpi=200)
    plt.close()


def two_bumps(rng):
    t = np.linspace(0, 1, 60)
    x = np.exp(-((t - 0.35) / 0.07) ** 2) + 0.05 * rng.normal(size=t.size)
    y = np.exp(-((t - 0.55) / 0.07) ** 2) + 0.05 * rng.normal(size=t.size)
    return x, y


@seaborn_style(font_scale=0.8)
def E_vs_gamma_figure(rng=None):
    """Expected alignment E between two shifted bumps, for increasing gamma (method section).
    rng: the notebook passes its own generator, so that the later cells draw the same numbers."""
    from softdtw import dtw_path, soft_dtw_alignment
    rng = np.random.default_rng(0) if rng is None else rng
    x, y = two_bumps(rng)
    A, _ = dtw_path(x, y)
    ii, jj = np.nonzero(A)
    gammas = [0.001, 0.01, 0.1, 1.0, 10.0]
    fig, axes = plt.subplots(1, len(gammas) + 1, figsize=(15, 2.9),
                             gridspec_kw={"width_ratios": [1.6] + [1] * len(gammas)})
    axes[0].plot(x, color="C0", label="$x$")
    axes[0].plot(y, color="C1", label="$y$")
    axes[0].set_title("two shifted bumps")
    axes[0].set_xlabel("time step")
    axes[0].set_ylabel("value")
    axes[0].legend(frameon=False)
    for ax, g in zip(axes[1:], gammas):
        _, E = soft_dtw_alignment(x, y, g)
        ax.imshow(E, cmap="viridis", origin="upper")
        ax.plot(jj, ii, color="white", lw=1.3, ls="--")  # optimal DTW path
        ax.set_title(f"$E$, $\\gamma={g:g}$")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_xlabel("$y_j$")
    axes[1].set_ylabel("$x_i$")
    plt.tight_layout()
    plt.savefig("figures/E_vs_gamma.png", dpi=200)
    plt.close()


def prior_figure():
    n = 60
    z = np.zeros((n, 1))  # identical constant series: all costs are zero
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.1))
    for ax, (title, kind, omega) in zip(axes, [("soft-DTW", "dtw", 0.0),
                                               ("soft-DTW$_\\omega$, $\\omega=0.5$", "adtw", 0.5),
                                               ("soft-DTW$_\\omega$, $\\omega=2$", "adtw", 2.0)]):
        Cd, Cv, Ch = edge_costs(z, z, kind, omega=omega)
        _, (Pd, Pv, Ph) = soft_dp(Cd, Cv, Ch, 1.0)
        ax.imshow((Pd + Pv + Ph)[1:, 1:], cmap="viridis")
        ax.set_title(title + ", $\\gamma=1$")
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig("figures/prior_zero_cost.png", dpi=200)
    plt.close()


@seaborn_style(font_scale=0.9)
def E_vs_omega_figure(gamma=0.1, omegas=(0.0, 0.1, 1.0)):
    """Slides: E and the optimal path of soft-DTW_omega on the two bumps of E_vs_gamma_figure."""
    x, y = two_bumps(np.random.default_rng(0))
    fig, axes = plt.subplots(1, len(omegas) + 1, figsize=(10.4, 2.9),
                             gridspec_kw={"width_ratios": [1.2] + [1] * len(omegas)})
    axes[0].plot(x, color="C0", label="$x$")
    axes[0].plot(y, color="C1", label="$y$")
    axes[0].set_title("two shifted bumps")
    axes[0].set_xlabel("time step")
    axes[0].set_ylabel("value")
    axes[0].legend(frameon=False)
    x, y = x[:, None], y[:, None]
    for ax, omega in zip(axes[1:], omegas):
        Cd, Cv, Ch = edge_costs(x, y, "adtw", omega=omega)
        E, A = ((sum(soft_dp(Cd, Cv, Ch, g)[1]))[1:, 1:] for g in (gamma, 1e-5))  # A: gamma -> 0
        ii, jj = np.nonzero(A > 0.5)
        ax.imshow(E, cmap="viridis")
        ax.plot(jj, ii, color="white", lw=1.3, ls="--")
        ax.set_title(("soft-DTW" if omega == 0 else "soft-DTW$_\\omega$") + f", $\\omega={omega:g}$")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_xlabel("$y_j$")
    axes[1].set_ylabel("$x_i$")
    plt.tight_layout()
    plt.savefig("figures/E_vs_omega_slides.png", dpi=200)
    plt.close()


@seaborn_style(font_scale=0.8)
def nearest_centroid_slides_figure(src="results/classification.csv",
                                   out="figures/nearest_centroid_slides.png"):
    """Accuracy of soft-DTW vs DBA centroids, one point per dataset (paper Fig. 7)."""
    cl = pd.read_csv(src)
    acc = cl[cl.method.isin(["DBA", "soft-DTW"])].groupby(["dataset", "method"]).acc.mean().unstack()
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    lo = min(0.4, np.floor(10 * acc.values.min()) / 10)
    ax.plot([lo, 1], [lo, 1], "k--", lw=0.8)
    ax.scatter(acc["DBA"], acc["soft-DTW"], color="C0", s=12 if len(acc) > 20 else None)
    ax.set_xlabel("DBA centroids: accuracy")
    ax.set_ylabel("soft-DTW centroids: accuracy")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


FORECAST_CURVES = {"Euclidean": ("Euclidean loss", "C0"),
                   "soft-DTW": ("soft-DTW", "C3"),
                   "soft-DTW_omega 0.1": ("soft-DTW$_\\omega$ ($\\omega=0.1$)", "C2"),
                   "soft-DTW_omega 1": ("soft-DTW$_\\omega$ ($\\omega=1$)", "C2")}


@seaborn_style(font_scale=0.8)
def forecast_figure(examples=(("ShapesAll", 0), ("GunPoint", 2), ("CBF", 1)),
                    curves=("soft-DTW", "soft-DTW_omega 1"),
                    out="figures/forecast_omega_examples.png"):
    z = np.load("results/forecast_omega_examples.npz")
    fig, axes = plt.subplots(1, len(examples), figsize=(10, 2.4))
    for ax, (name, k) in zip(axes, examples):
        inp, truth = z[f"{name}/input"][k], z[f"{name}/truth"][k]
        t = np.arange(len(inp) + len(truth))
        ax.plot(t[:len(inp)], inp, color="k", lw=1, label="input")
        ax.plot(t[len(inp):], truth, color="k", lw=1, ls="--", label="ground truth")
        for key in curves:
            label, color = FORECAST_CURVES[key]
            ax.plot(t[len(inp):], z[f"{name}/{key}"][k], color=color, lw=1.2, label=label)
        ax.set_title(name)
        ax.set_xlabel("time step")
    axes[0].set_ylabel("value (z-normalised)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2 + len(curves),
               fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.savefig(out, dpi=200)
    plt.close()


def nearest_centroid_full_figure():
    """Fig. 7 on the 79 datasets of the paper (results_full/)."""
    nearest_centroid_slides_figure("results_full/classification.csv", "figures/nearest_centroid_full.png")


def forecast_slides_figure():
    """Slides version, before soft-DTW_omega is introduced: Euclidean loss vs soft-DTW."""
    forecast_figure(curves=("Euclidean", "soft-DTW"), out="figures/forecast_examples_slides.png")


def forecast_omega01_figure():
    """Slides: Euclidean loss vs soft-DTW vs soft-DTW_omega with omega = 0.1."""
    forecast_figure(curves=("Euclidean", "soft-DTW", "soft-DTW_omega 0.1"), out="figures/forecast_omega01_examples.png")


def forecast_omega1_slides_figure():
    """Slides: the same with omega = 1."""
    forecast_figure(curves=("Euclidean", "soft-DTW", "soft-DTW_omega 1"), out="figures/forecast_omega_examples_slides.png")


@seaborn_style(font_scale=0.8)
def degenerate_forecast_figure(name="ShapesAll", k=0, out="figures/degenerate_forecast_slides.png"):
    """Slides: the soft-DTW forecast of ShapesAll (left) and how DTW matches it with the truth (right):
    one point of the flat forecast is matched with a whole segment of the truth."""
    from tslearn.metrics import dtw_path
    z = np.load("results/forecast_omega_examples.npz")
    inp, truth = z[f"{name}/input"][k], z[f"{name}/truth"][k]
    pred, eucl = z[f"{name}/soft-DTW"][k], z[f"{name}/Euclidean"][k]
    n0 = len(inp)
    t = np.arange(n0 + len(truth))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1, 1.25]})

    ax = axes[0]
    ax.plot(t[:n0], inp, color="k", lw=1, label="input")
    ax.plot(t[n0:], truth, color="k", lw=1, ls="--", label="ground truth")
    ax.plot(t[n0:], eucl, color=FORECAST_CURVES["Euclidean"][1], lw=1.2, label="Euclidean loss")
    ax.plot(t[n0:], pred, color=FORECAST_CURVES["soft-DTW"][1], lw=1.2, label="soft-DTW")
    ax.set_title(f"{name}: forecasts of the last 40%")
    ax.set_xlabel("time step")
    ax.set_ylabel("value (z-normalised)")

    ax = axes[1]
    path, _ = dtw_path(pred, truth)
    top = pred + 3  # offset for display only
    for i, j in path[::3]:
        ax.plot([t[n0 + i], t[n0 + j]], [top[i], truth[j]], color="0.4", lw=0.6)
    ax.plot(t[n0:], top, color=FORECAST_CURVES["soft-DTW"][1], lw=1.2)
    ax.plot(t[n0:], truth, color="k", lw=1.2, ls="--")
    # the two largest fans: one truth point <- many forecast points, one forecast point -> many truth points
    j_fan = np.bincount([j for _, j in path]).argmax()
    i_fan = np.bincount([i for i, _ in path]).argmax()
    n_j = sum(1 for _, j in path if j == j_fan)
    n_i = sum(1 for i, _ in path if i == i_fan)
    ax.annotate(f"{n_j} forecast points\nmatched with this one", xy=(t[n0 + j_fan], truth[j_fan]),
                xytext=(t[n0 + j_fan] + 25, truth[j_fan] - 1.0), fontsize=8,
                arrowprops=dict(arrowstyle="->", color="k", lw=0.8))
    ax.annotate(f"this one matched\nwith {n_i} truth points", xy=(t[n0 + i_fan], top[i_fan]),
                xytext=(t[n0 + i_fan] - 95, top[i_fan] + 0.4), fontsize=8,
                arrowprops=dict(arrowstyle="->", color="k", lw=0.8))
    ax.set_title("how DTW matches the soft-DTW forecast with the truth")
    ax.set_xlabel("time step")
    ax.set_yticks([])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.savefig(out, dpi=200)
    plt.close(fig)


def data_alignment_figure():
    """Slides: two series of the same class on CBF and GunPoint, matched point to point
    (Euclidean distance, figures/data_alignment_euclidean.png) and by DTW (figures/data_alignment.png)."""
    from tslearn.metrics import dtw_path

    ucr = UCR_UEA_datasets(use_cache=True)
    pairs = {}
    for name in ["CBF", "GunPoint"]:
        X, y, _, _ = ucr.load_dataset(name)
        pairs[name] = X[np.where(y == y[0])[0][:2], :, 0]
    for mode, out in [("euclidean", "figures/data_alignment_euclidean.png"), ("dtw", "figures/data_alignment.png")]:
        with seaborn_style():
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
            for ax, (name, (a, b)) in zip(axes, pairs.items()):
                path, dist = dtw_path(a, b)
                if mode == "dtw":
                    gain = 1 - dist ** 2 / ((a - b) ** 2).sum()
                    title = f"{name}: DTW alignment, DTW gain {gain:.2f}"
                else:
                    path = [(i, i) for i in range(len(a))]
                    title = f"{name}: Euclidean, point $i$ with point $i$"
                top = b + 4  # offset for display only
                for i, j in path[::4]:  # one matched pair in four, evenly spread along the path
                    ax.plot([i, j], [a[i], top[j]], color="0.4", lw=0.7)
                ax.plot(a, color="C0", label="series 1")
                ax.plot(top, color="C1", label="series 2")
                ax.set_title(title, fontsize=11)
                ax.set_xlabel("time step")
                ax.set_ylabel("value (z-normalised)")
                # series 2 is drawn 4 units higher: each series gets its own scale, in its colour
                ticks = [-1, 0, 1, 2]
                ax.set_yticks(ticks + [t + 4 for t in ticks], ticks * 2)
                for k, label in enumerate(ax.get_yticklabels()):
                    label.set_color("C0" if k < len(ticks) else "C1")
            fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
            plt.tight_layout(rect=(0, 0.08, 1, 1))
            plt.savefig(out, dpi=200)
            plt.close(fig)


if __name__ == "__main__":
    for f in (barycenters_figure, barycenters_slides_figure, interpolation_figure, kmeans_figure, prior_figure, E_vs_omega_figure, forecast_figure, forecast_slides_figure, forecast_omega01_figure, forecast_omega1_slides_figure, degenerate_forecast_figure, E_vs_gamma_figure, nearest_centroid_slides_figure, nearest_centroid_full_figure, data_alignment_figure):
        f()
        print(f.__name__, "done", flush=True)
