import numpy as np
from numba import njit

from .core import _as_2d, sqeuclidean_cost


@njit(cache=True)
def _softmin3(a, b, c, gamma):
    mn = min(a, b, c)
    if mn == np.inf:
        return np.inf
    if gamma == 0.0:
        return mn
    s = np.exp(-(a - mn) / gamma) + np.exp(-(b - mn) / gamma) + np.exp(-(c - mn) / gamma)
    return mn - gamma * np.log(s)


@njit(cache=True)
def soft_dp_forward(Cd, Cv, Ch, gamma):
    n1, m1 = Cd.shape
    R = np.full((n1, m1), np.inf)
    R[0, 0] = 0.0
    for i in range(n1):
        for j in range(m1):
            if i == 0 and j == 0:
                continue
            d = R[i - 1, j - 1] + Cd[i, j] if (i > 0 and j > 0) else np.inf
            v = R[i - 1, j] + Cv[i, j] if i > 0 else np.inf
            h = R[i, j - 1] + Ch[i, j] if j > 0 else np.inf
            R[i, j] = _softmin3(d, v, h, gamma)
    return R


@njit(cache=True)
def _edge_weight(r_to, r_from, cost, gamma):
    if r_to == np.inf or r_from == np.inf or cost == np.inf:
        return 0.0
    if gamma == 0.0:
        return 1.0 if abs(r_from + cost - r_to) < 1e-12 * max(1.0, abs(r_to)) else 0.0
    return np.exp((r_to - r_from - cost) / gamma)


@njit(cache=True)
def soft_dp_backward(Cd, Cv, Ch, R, gamma):
    n1, m1 = Cd.shape
    e = np.zeros((n1, m1))
    Pd = np.zeros((n1, m1))
    Pv = np.zeros((n1, m1))
    Ph = np.zeros((n1, m1))
    e[n1 - 1, m1 - 1] = 1.0
    for i in range(n1 - 1, -1, -1):
        for j in range(m1 - 1, -1, -1):
            if e[i, j] == 0.0:
                continue
            if i > 0 and j > 0:
                w = _edge_weight(R[i, j], R[i - 1, j - 1], Cd[i, j], gamma)
                Pd[i, j] = e[i, j] * w
                e[i - 1, j - 1] += Pd[i, j]
            if i > 0:
                w = _edge_weight(R[i, j], R[i - 1, j], Cv[i, j], gamma)
                Pv[i, j] = e[i, j] * w
                e[i - 1, j] += Pv[i, j]
            if j > 0:
                w = _edge_weight(R[i, j], R[i, j - 1], Ch[i, j], gamma)
                Ph[i, j] = e[i, j] * w
                e[i, j - 1] += Ph[i, j]
    return Pd, Pv, Ph


def soft_dp(Cd, Cv, Ch, gamma):
    if gamma <= 0:
        raise ValueError("the backward pass needs gamma > 0 (use soft_dp_forward for gamma = 0)")
    R = soft_dp_forward(Cd, Cv, Ch, float(gamma))
    return R[-1, -1], soft_dp_backward(Cd, Cv, Ch, R, float(gamma))


@njit(cache=True)
def adtw_value_and_usage(D_, omega, gamma, R, e, W):
    n1, m1 = D_.shape
    R[0, :] = np.inf
    R[:, 0] = np.inf
    R[0, 0] = 0.0
    for i in range(1, n1):
        for j in range(1, m1):
            c = D_[i, j]
            cw = c + omega
            R[i, j] = _softmin3(R[i - 1, j - 1] + c, R[i - 1, j] + cw, R[i, j - 1] + cw, gamma)
    e[:, :] = 0.0
    e[n1 - 1, m1 - 1] = 1.0
    for i in range(n1 - 1, 0, -1):
        for j in range(m1 - 1, 0, -1):
            eij = e[i, j]
            if eij == 0.0:
                W[i - 1, j - 1] = 0.0
                continue
            c = D_[i, j]
            cw = c + omega
            pd = eij * _edge_weight(R[i, j], R[i - 1, j - 1], c, gamma)
            e[i - 1, j - 1] += pd
            pv = eij * _edge_weight(R[i, j], R[i - 1, j], cw, gamma)
            e[i - 1, j] += pv
            ph = eij * _edge_weight(R[i, j], R[i, j - 1], cw, gamma)
            e[i, j - 1] += ph
            W[i - 1, j - 1] = pd + pv + ph
    return R[n1 - 1, m1 - 1]


@njit(cache=True)
def adtw_forward_value(x, c, gamma, omega, R):
    n, m, p = x.shape[0], c.shape[0], x.shape[1]
    R[0, :] = np.inf
    R[:, 0] = np.inf
    R[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d2 = 0.0
            for k in range(p):
                diff = x[i - 1, k] - c[j - 1, k]
                d2 += diff ** 2
            cw = d2 + omega
            R[i, j] = _softmin3(R[i - 1, j - 1] + d2, R[i - 1, j] + cw, R[i, j - 1] + cw, gamma)
    return R[n, m]


def adtw_value_and_grad(x, y, gamma, omega):
    if gamma <= 0:
        raise ValueError("the backward pass needs gamma > 0 (use soft_dp_forward for gamma = 0)")
    x, y = _as_2d(x), _as_2d(y)
    n, m = x.shape[0], y.shape[0]
    D = np.zeros((n + 1, m + 1))
    D[1:, 1:] = sqeuclidean_cost(x, y)
    R = np.empty((n + 1, m + 1))
    e = np.empty((n + 1, m + 1))
    W = np.empty((n, m))
    value = adtw_value_and_usage(D, float(omega), float(gamma), R, e, W)
    grad = 2.0 * (W.sum(1)[:, None] * x - W @ y)
    return value, grad


def _forbid_borders(C):
    C[0, :] = np.inf
    C[:, 0] = np.inf
    return C


def _pad(M):
    n, m = M.shape
    out = np.zeros((n + 1, m + 1))
    out[1:, 1:] = M
    return out


def edge_costs(x, y, kind="dtw", omega=0.0):
    D = _pad(sqeuclidean_cost(x, y))
    if kind == "dtw":
        Cd = _forbid_borders(D.copy())
        return Cd, Cd.copy(), Cd.copy()
    if kind == "adtw":
        Cd = _forbid_borders(D.copy())
        Cw = _forbid_borders(D + omega)
        return Cd, Cw, Cw.copy()
    raise ValueError(kind)


def _grad_x(x, y, P):
    x, y = _as_2d(x), _as_2d(y)
    W = sum(Q[1:, 1:] for Q in P)
    return 2.0 * (W.sum(1)[:, None] * x - W @ y)


def soft_distance(x, y, gamma, kind="dtw", **params):
    Cd, Cv, Ch = edge_costs(x, y, kind, **params)
    return soft_dp_forward(Cd, Cv, Ch, float(gamma))[-1, -1]


def soft_distance_value_and_grad(x, y, gamma, kind="dtw", **params):
    if kind == "adtw":
        return adtw_value_and_grad(x, y, gamma, params.get("omega", 0.0))
    Cd, Cv, Ch = edge_costs(x, y, kind, **params)
    value, P = soft_dp(Cd, Cv, Ch, gamma)
    return value, _grad_x(x, y, P)


def expected_warps(x, y, gamma, omega=0.0):
    Cd, Cv, Ch = edge_costs(x, y, "adtw", omega=omega)
    _, (Pd, Pv, Ph) = soft_dp(Cd, Cv, Ch, gamma)
    return Pv.sum() + Ph.sum()
