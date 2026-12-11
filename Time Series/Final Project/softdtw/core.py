import numpy as np
from numba import njit


def _as_2d(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("time series must have shape (n,) or (n, p)")
    return x


def sqeuclidean_cost(x, y):
    x, y = _as_2d(x), _as_2d(y)
    sq = (x ** 2).sum(1)[:, None] + (y ** 2).sum(1)[None, :] - 2.0 * x @ y.T
    return np.maximum(sq, 0.0)


@njit(cache=True)
def _softmin3(a, b, c, gamma):
    m = min(a, b, c)
    if m == np.inf:
        return np.inf
    s = np.exp(-(a - m) / gamma) + np.exp(-(b - m) / gamma) + np.exp(-(c - m) / gamma)
    return m - gamma * np.log(s)


@njit(cache=True)
def sdtw_forward(D, gamma):
    n, m = D.shape
    R = np.full((n + 2, m + 2), np.inf)
    R[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if gamma == 0.0:
                prev = min(R[i - 1, j - 1], R[i - 1, j], R[i, j - 1])
            else:
                prev = _softmin3(R[i - 1, j - 1], R[i - 1, j], R[i, j - 1], gamma)
            R[i, j] = D[i - 1, j - 1] + prev
    return R


@njit(cache=True)
def sdtw_backward(D, R, gamma):
    n, m = D.shape
    D_ = np.zeros((n + 2, m + 2))
    D_[1:n + 1, 1:m + 1] = D
    R_ = R.copy()
    R_[:, m + 1] = -np.inf
    R_[n + 1, :] = -np.inf
    R_[n + 1, m + 1] = R[n, m]
    E = np.zeros((n + 2, m + 2))
    E[n + 1, m + 1] = 1.0
    for i in range(n, 0, -1):
        for j in range(m, 0, -1):
            a = np.exp((R_[i + 1, j] - R_[i, j] - D_[i + 1, j]) / gamma)
            b = np.exp((R_[i, j + 1] - R_[i, j] - D_[i, j + 1]) / gamma)
            c = np.exp((R_[i + 1, j + 1] - R_[i, j] - D_[i + 1, j + 1]) / gamma)
            E[i, j] = a * E[i + 1, j] + b * E[i, j + 1] + c * E[i + 1, j + 1]
    return E[1:n + 1, 1:m + 1]


def soft_dtw(x, y, gamma=1.0):
    D = sqeuclidean_cost(x, y)
    R = sdtw_forward(D, float(gamma))
    return R[D.shape[0], D.shape[1]]


def soft_dtw_alignment(x, y, gamma=1.0):
    if gamma <= 0:
        raise ValueError("soft alignment requires gamma > 0; use dtw_path for gamma = 0")
    D = sqeuclidean_cost(x, y)
    R = sdtw_forward(D, float(gamma))
    E = sdtw_backward(D, R, float(gamma))
    return R[D.shape[0], D.shape[1]], E


def jacobian_product_sqeuclidean(x, y, E):
    x, y = _as_2d(x), _as_2d(y)
    return 2.0 * (E.sum(1)[:, None] * x - E @ y)


def soft_dtw_value_and_grad(x, y, gamma=1.0):
    x, y = _as_2d(x), _as_2d(y)
    value, E = soft_dtw_alignment(x, y, gamma)
    grad = jacobian_product_sqeuclidean(x, y, E)
    return value, grad


def dtw(x, y):
    return soft_dtw(x, y, gamma=0.0)


def dtw_path(x, y):
    D = sqeuclidean_cost(x, y)
    R = sdtw_forward(D, 0.0)
    n, m = D.shape
    A = np.zeros((n, m))
    i, j = n, m
    A[i - 1, j - 1] = 1.0
    while i > 1 or j > 1:
        diag = R[i - 1, j - 1]
        up = R[i - 1, j]
        left = R[i, j - 1]
        if diag <= up and diag <= left:
            i, j = i - 1, j - 1
        elif up <= left:
            i = i - 1
        else:
            j = j - 1
        A[i - 1, j - 1] = 1.0
    return A, R[n, m]


def dtw_value_and_subgrad(x, y):
    x, y = _as_2d(x), _as_2d(y)
    A, value = dtw_path(x, y)
    return value, jacobian_product_sqeuclidean(x, y, A)
