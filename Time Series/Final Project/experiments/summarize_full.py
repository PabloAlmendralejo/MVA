import os

os.environ.setdefault("SOFTDTW_FULL", "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.datasets import OUT

G = [1.0, 0.1, 0.01, 0.001]
PAPER1 = {("DBA", "random"): [41, 94, 100, 97], ("DBA", "euclidean"): [4, 47, 80, 90],
          ("subgradient", "random"): [96, 97, 97, 97], ("subgradient", "euclidean"): [35, 72, 92, 97]}
PAPER3 = {("dtw", "random"): [3.46, 3.55, 3.33, 2.79, 1.87],
          ("dtw", "euclidean"): [4.21, 3.96, 3.42, 2.12, 1.29],
          ("euclid", "random"): [1.05, 2.41, 3.42, 4.13, 3.99],
          ("euclid", "euclidean"): [1.70, 2.99, 3.38, 3.64, 3.29]}
PAPER2 = {("DBA", "random"): [16, 25, 60, 77], ("DBA", "euclidean"): [29, 24, 55, 69],
          ("subgradient", "random"): [42, 58, 76, 96], ("subgradient", "euclidean"): [46, 50, 66, 84]}
OMEGAS = [0.1, 1.0]


def pct(mask):
    return round(100 * float(mask.mean()), 1)


def median_ratio(a, b, digits=3):
    return round(float((a / b).median()), digits)


def read_forecast(src):
    f = pd.read_csv(src)
    f["omega"] = f.omega.fillna(0.0)
    return f


def forecast_omega_ranks(src):
    f = read_forecast(src)
    rows = []
    for metric in ["dtw", "euclid"]:
        for init in ["random", "euclidean"]:
            x = f[f.init == init]
            for om in [0.0] + OMEGAS:
                cols = {"Euclidean": x[x.model == "Euclidean"].set_index("dataset")[metric]}
                for g in G:
                    sel = x[(x.model != "Euclidean") & (x.gamma == g) & (x.omega == om)]
                    cols[g] = sel.set_index("dataset")[metric]
                rank = pd.DataFrame(cols).rank(axis=1).mean()
                row = dict(metric=metric, init=init, omega=om, euclidean_net=round(rank["Euclidean"], 2))
                for g in G:
                    row[f"gamma={g}"] = round(rank[g], 2)
                rows.append(row)
    return pd.DataFrame(rows)


def forecast_omega_vs_softdtw(src):
    f = read_forecast(src)
    rows = []
    for init in ["random", "euclidean"]:
        x = f[f.init == init]
        p = x[x.model != "Euclidean"].pivot_table(index="dataset", columns=["gamma", "omega"],
                                                  values=["dtw", "euclid", "t_max_err", "t_min_err"])
        eu = x[x.model == "Euclidean"].set_index("dataset").reindex(p.index)
        for g in G:
            for om in [0.0] + OMEGAS:
                dtw, euclid = p[("dtw", g, om)], p[("euclid", g, om)]
                row = dict(init=init, gamma=g, omega=om)
                row["median_t_max_err_pct"] = round(float(p[("t_max_err", g, om)].median()), 2)
                row["median_t_min_err_pct"] = round(float(p[("t_min_err", g, om)].median()), 2)
                row["n_datasets_dtw_over_1p5x_euclidean_net"] = int((dtw > 1.5 * eu.dtw).sum())
                row["n_datasets_euclid_over_10x_euclidean_net"] = int((euclid > 10 * eu.euclid).sum())
                if om > 0:
                    soft_dtw, soft_euclid = p[("dtw", g, 0.0)], p[("euclid", g, 0.0)]
                    row["median_dtw_ratio_vs_softDTW"] = median_ratio(dtw, soft_dtw)
                    row["median_euclid_ratio_vs_softDTW"] = median_ratio(euclid, soft_euclid)
                    row["pct_datasets_lower_dtw"] = pct(dtw < soft_dtw)
                    row["pct_datasets_lower_euclid"] = pct(euclid < soft_euclid)
                rows.append(row)
    return pd.DataFrame(rows)


def forecast_vs_euclidean_net(src):
    f = read_forecast(src)
    rows = []
    for init in ["random", "euclidean"]:
        x = f[f.init == init]
        eu = x[x.model == "Euclidean"].set_index("dataset")
        for g in G:
            for om in [0.0] + OMEGAS:
                s = x[(x.model != "Euclidean") & (x.gamma == g) & (x.omega == om)]
                s = s.set_index("dataset").reindex(eu.index)
                rows.append(dict(init=init, gamma=g, omega=om,
                                 median_dtw_ratio_vs_euclidean_net=median_ratio(s.dtw, eu.dtw),
                                 pct_datasets_lower_dtw=pct(s.dtw < eu.dtw),
                                 median_euclid_ratio_vs_euclidean_net=median_ratio(s.euclid, eu.euclid),
                                 pct_datasets_lower_euclid=pct(s.euclid < eu.euclid),
                                 pct_datasets_lower_on_both=pct((s.dtw < eu.dtw) & (s.euclid < eu.euclid))))
    return pd.DataFrame(rows)


def best_on_validation(df, keys):
    df = df.sort_values(list(keys))
    best = df.loc[df.groupby(["dataset", "split"]).val_acc.idxmax()]
    return best.groupby("dataset").acc.mean()


def classification_omega_by_dataset(src):
    all_gammas = pd.read_csv(os.path.join(os.path.dirname(src), "classification_all_gammas.csv"))
    omega = pd.read_csv(src)
    soft = all_gammas[all_gammas.method == "soft-DTW"]
    omega_gammas = sorted(omega.gamma.unique())
    soft5 = soft[np.isclose(soft.gamma.values[:, None], omega_gammas).any(1)]
    base = all_gammas[all_gammas.method != "soft-DTW"].groupby(["dataset", "method"]).acc.mean().unstack()
    table = pd.DataFrame({
        "soft-DTW_15_gammas": best_on_validation(soft, ["gamma"]),
        "soft-DTW_5_gammas": best_on_validation(soft5, ["gamma"]),
        "soft-DTW_omega_5_gammas_x_2_omegas": best_on_validation(omega, ["gamma", "omega"]),
        "soft-DTW_omega_0.1_5_gammas": best_on_validation(omega[omega.omega == 0.1], ["gamma"]),
        "soft-DTW_omega_1_5_gammas": best_on_validation(omega[omega.omega == 1.0], ["gamma"]),
        "DBA": base["DBA"],
        "Euclidean_NC": base["Euclidean NC"],
    })
    return table.round(4)


def classification_omega_summary(src):
    t = classification_omega_by_dataset(src)
    ref = t["soft-DTW_5_gammas"]
    rows = []
    for c in t.columns:
        row = dict(method=c, mean_acc=round(float(t[c].mean()), 4))
        if c != "soft-DTW_5_gammas":
            row["pct_datasets_better"] = pct(t[c] > ref + 1e-12)
            row["pct_datasets_tied"] = pct(abs(t[c] - ref) <= 1e-12)
            row["pct_datasets_worse"] = pct(t[c] < ref - 1e-12)
            row["mean_diff"] = round(float((t[c] - ref).mean()), 4)
            row["wilcoxon_p"] = round(float(wilcoxon(t[c], ref, zero_method="zsplit").pvalue), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def table2_subset(src):
    k = pd.read_csv(src)
    e = k.set_index(["dataset", "init", "method", "gamma"]).energy
    rows = []
    for (comp, init), paper in PAPER2.items():
        c = e.xs((init, comp), level=["init", "method"]).droplevel("gamma")
        for g, pv in zip(G, paper):
            s = e.xs((init, "soft-DTW", g), level=["init", "method", "gamma"])
            rows.append(dict(compared_with=comp, init=init, gamma=g,
                             ours_pct_41_datasets=pct(s < c.reindex(s.index)),
                             paper_pct_57_58_datasets=pv))
    return pd.DataFrame(rows)


def kmeans_omega_summary(src):
    k = pd.read_csv(src)
    k["gamma"] = k.gamma.fillna(-1)
    k["omega"] = k.omega.fillna(0.0)
    p = k.pivot_table(index=["dataset", "init"], columns=["method", "gamma", "omega"],
                      values=["energy", "ari", "nmi"])
    rows = []
    for init in ["random", "euclidean"]:
        x = p.xs(init, level="init")
        for g in G:
            for om in OMEGAS:
                omega_ari = x[("ari", "soft-DTW_omega", g, om)]
                soft_ari = x[("ari", "soft-DTW", g, 0.0)]
                omega_energy = x[("energy", "soft-DTW_omega", g, om)]
                soft_energy = x[("energy", "soft-DTW", g, 0.0)]
                dba_energy = x[("energy", "DBA", -1, 0.0)]
                rows.append(dict(
                    init=init, gamma=g, omega=om,
                    mean_ari_omega=round(float(omega_ari.mean()), 3),
                    mean_ari_softDTW=round(float(soft_ari.mean()), 3),
                    mean_ari_DBA=round(float(x[("ari", "DBA", -1, 0.0)].mean()), 3),
                    mean_nmi_omega=round(float(x[("nmi", "soft-DTW_omega", g, om)].mean()), 3),
                    mean_nmi_softDTW=round(float(x[("nmi", "soft-DTW", g, 0.0)].mean()), 3),
                    ari_wilcoxon_p_vs_softDTW=round(float(wilcoxon(omega_ari, soft_ari, zero_method="zsplit").pvalue), 4),
                    median_energy_ratio_vs_softDTW=median_ratio(omega_energy, soft_energy),
                    pct_datasets_lower_energy_than_softDTW=pct(omega_energy < soft_energy),
                    pct_datasets_lower_energy_than_DBA=pct(omega_energy < dba_energy)))
    return pd.DataFrame(rows)


def table1(src):
    b = pd.read_csv(src)
    m = b.groupby(["dataset", "init", "method", "gamma"], dropna=False).loss.mean()
    rows = []
    for (comp, init), paper in PAPER1.items():
        c = m.xs((init, comp), level=["init", "method"]).droplevel("gamma")
        for g, pv in zip(G, paper):
            s = m.xs((init, "soft-DTW", g), level=["init", "method", "gamma"])
            rows.append(dict(compared_with=comp, init=init, gamma=g,
                             ours_pct=round(100 * (s < c.reindex(s.index)).mean(), 1), paper_pct=pv))
    return pd.DataFrame(rows)


def table3(src):
    f = pd.read_csv(src)
    rows = []
    for (metric, init), paper in PAPER3.items():
        x = f[f.init == init].copy()
        x["key"] = x.model.where(x.model == "Euclidean", "soft-DTW gamma=" + x.gamma.astype(str))
        p = x.pivot_table(index="dataset", columns="key", values=metric)
        rank = p.rank(axis=1).mean()
        keys = ["Euclidean"] + [f"soft-DTW gamma={g}" for g in G]
        for k, pv in zip(keys, paper):
            rows.append(dict(metric=metric, init=init, model=k, ours_rank=round(rank[k], 2), paper_rank=pv,
                             median_error_ratio_vs_euclidean_net=median_ratio(p[k], p["Euclidean"])))
    return pd.DataFrame(rows)


def join_gammas(values):
    return " / ".join(f"{v:.3g}" for v in values)


def fig7(src):
    c = pd.read_csv(src)
    a = c.groupby(["dataset", "method"]).acc.mean().unstack()
    a["selected_gammas_soft-DTW"] = c[c.method == "soft-DTW"].groupby("dataset").gamma.apply(join_gammas)
    a["soft-DTW_minus_DBA"] = a["soft-DTW"] - a["DBA"]
    return a.round(4)


def omega_barycenters(src):
    w = pd.read_csv(src)
    w["gamma"] = w.gamma.fillna(-1)
    w["omega"] = w.omega.fillna(0)
    levels = ["init", "method", "gamma", "omega"]
    rows = []
    for loss in ["train_loss", "heldout_loss"]:
        mean = w.groupby(["dataset", "init", "method", "gamma", "omega"])[loss].mean()
        pairs = w.pivot_table(index=["dataset", "rep", "cls", "init"], columns=["method", "gamma", "omega"],
                              values=loss)
        for init in ["random", "euclidean"]:
            dba = mean.xs((init, "DBA"), level=["init", "method"]).droplevel(["gamma", "omega"])
            x = pairs.xs(init, level="init")
            for om in [0.0, 0.1, 1.0]:
                meth = "soft-DTW" if om == 0 else "soft-DTW_omega"
                for g in G:
                    s = mean.xs((init, meth, g, om), level=levels)
                    d = dba.reindex(s.index)
                    z = mean.xs((init, "soft-DTW", g, 0.0), level=levels)
                    ok = s.notna() & d.notna()
                    row = dict(loss=loss, init=init, method=meth, gamma=g, omega=om)
                    row["pct_datasets_better_than_DBA"] = round(100 * (s[ok] < d[ok]).mean(), 1)
                    if om == 0:
                        row["pct_datasets_better_than_softDTW_same_gamma"] = np.nan
                    else:
                        row["pct_datasets_better_than_softDTW_same_gamma"] = round(100 * (s[ok] < z[ok]).mean(), 1)
                    row["median_ratio_vs_DBA"] = median_ratio(x[(meth, g, om)], x[("DBA", -1, 0.0)])
                    if om == 0:
                        row["median_ratio_vs_softDTW"] = np.nan
                    else:
                        row["median_ratio_vs_softDTW"] = median_ratio(x[(meth, g, om)], x[("soft-DTW", g, 0.0)])
                    rows.append(row)
    return pd.DataFrame(rows)


JOBS = [
    ("barycenters.csv", table1, "table1_barycenters_vs_paper.csv", False),
    ("forecast.csv", table3, "table3_forecast_vs_paper.csv", False),
    ("classification.csv", fig7, "fig7_classification_by_dataset.csv", True),
    ("barycenters_omega.csv", omega_barycenters, "barycenters_omega_summary.csv", False),
    ("forecast_omega.csv", forecast_omega_ranks, "forecast_omega_ranks.csv", False),
    ("forecast_omega.csv", forecast_omega_vs_softdtw, "forecast_omega_vs_softdtw.csv", False),
    ("forecast_omega.csv", forecast_vs_euclidean_net, "forecast_omega_vs_euclidean_net.csv", False),
    ("classification_omega_all.csv", classification_omega_by_dataset, "classification_omega_by_dataset.csv", True),
    ("classification_omega_all.csv", classification_omega_summary, "classification_omega_summary.csv", False),
    ("kmeans_subset.csv", table2_subset, "table2_kmeans_subset_vs_paper.csv", False),
    ("kmeans_subset.csv", kmeans_omega_summary, "kmeans_subset_omega_summary.csv", False),
]


if __name__ == "__main__":
    out = os.path.join(OUT, "summary")
    os.makedirs(out, exist_ok=True)
    for src, fn, dst, index in JOBS:
        src_path = os.path.join(OUT, src)
        if not os.path.exists(src_path):
            continue
        fn(src_path).to_csv(os.path.join(out, dst), index=index)
        print("wrote", os.path.join(out, dst))
