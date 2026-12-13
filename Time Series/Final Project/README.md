# Soft-DTW project

Re-implementation and analysis of Cuturi & Blondel, *Soft-DTW: a Differentiable Loss Function for Time-Series* (ICML 2017), plus an extension: soft-DTW with a warping penalty ω on time-stretching steps (soft-DTW_ω).

## Contents
```
notebook.ipynb        main notebook: method and verification, data diagnosis,
                      all experiments (rebuilt from results_full/), extension
report/               report (main.tex, main.pdf)
softdtw/              the implementation
  core.py             forward (Algorithm 1) and backward (Algorithm 2) in Numba,
                      gradient, hard DTW and its path
  softdp.py           soft dynamic program with per-step costs: soft-DTW and
                      soft-DTW_ω (kind="adtw")
  torch_sdtw.py       PyTorch loss SoftDTWLoss(gamma, omega), hand-written backward
  torch_sdtw_diag.py  pure-PyTorch anti-diagonal version (GPU-ready)
  barycenter.py       soft-DTW barycenters (L-BFGS), DBA (tslearn), subgradient method
  omega.py            barycenters and pairwise distances for soft-DTW_ω
  clustering.py       k-means and nearest-centroid classifier
experiments/          one script per experiment (see below), data_diagnosis.py,
                      make_figures.py, bench_gpu.py; datasets.py (the paper's
                      dataset lists), summarize_full.py
tests/                test-suite: brute-force enumeration of alignments, finite
                      differences, tslearn, autograd
results_full/         results of the experiments on the paper's dataset lists (used by
                      the report, the slides and the notebook), with a README
figures/              figures of the report
```

## Experiments
Run them from the project root, e.g. `python -m experiments.exp_kmeans`. Without `SOFTDTW_FULL=1` (below) the scripts run a reduced version on a few datasets, for development, and write to `results/` (not included). Each script checkpoints every job in a `*_parts/` folder, so an interrupted run resumes where it stopped.

| Experiment (paper) | soft-DTW, DBA, subgradient | soft-DTW_ω |
|---|---|---|
| Barycenters (Table 1) | `exp_barycenters` | `exp_barycenters_omega` (argument `extra` for γ = 1, 0.001) |
| k-means (Table 2) | `exp_kmeans` | `exp_kmeans_omega` |
| Nearest centroid (Fig. 7) | `exp_classification` | `exp_classification_omega` |
| Forecasting (Table 3) | `exp_forecast` | `exp_forecast_omega` (γ = 0.01), `exp_forecast_omega_gammas` |

Also: `python -m experiments.data_diagnosis full` (Data section, writes `results_full/data_diagnosis.csv`) and `python -m experiments.make_figures` (qualitative figures).

### Full-paper runs
With `SOFTDTW_FULL=1` the scripts use the paper's dataset lists (`experiments/datasets.py`) and write to `results_full/`:
```bash
SOFTDTW_FULL=1 python -m experiments.exp_barycenters 20   # 20 = parallel jobs
```
k-means runs on the 41 cheapest of the paper's 57–58 datasets with `python -m experiments.exp_kmeans_subset 20` (all methods, soft-DTW_ω included). `python -m experiments.summarize_full` writes the tables of `results_full/summary/`; `results_full/README.md` describes the results and how they compare with the paper. The full runs take days on a laptop.

## Setup (Windows, Python ≥ 3.11)
```bash
python -m venv .venv
.venv/Scripts/python -m pip install numpy scipy numba torch matplotlib seaborn pandas joblib tslearn scikit-learn pytest ipykernel nbformat nbclient
.venv/Scripts/python -m ipykernel install --user --name softdtw --display-name "Python (softdtw)"
.venv/Scripts/python -m pytest tests -q   # should print 83 passed
```
UCR datasets are downloaded automatically by `tslearn` on first use. Do not run two experiments at the same time (each one already uses all cores).

For the report: a LaTeX distribution (MiKTeX or TeX Live) and the VS Code extension *LaTeX Workshop*; `.vscode/settings.json` builds `report/main.tex` on save.
