import numpy as np
from scipy.optimize import minimize
from tslearn.barycenters import dtw_barycenter_averaging_petitjean

from .core import (_as_2d, dtw, dtw_value_and_subgrad, soft_dtw_value_and_grad)


def _weights(Y, weights):
    N = len(Y)
    w = np.full(N, 1.0 / N) if weights is None else np.asarray(weights, float)
    return w / np.array([len(y) for y in Y])


def dtw_barycenter_loss(x, Y, weights=None):
    c = _weights(Y, weights)
    return float(sum(ci * dtw(x, y) for ci, y in zip(c, Y)))


def softdtw_objective(x, Y, gamma, weights=None):
    x = _as_2d(x)
    c = _weights(Y, weights)
    value, grad = 0.0, np.zeros_like(x)
    for ci, y in zip(c, Y):
        v, g = soft_dtw_value_and_grad(x, y, gamma)
        value += ci * v
        grad += ci * g
    return value, grad


def softdtw_barycenter(Y, gamma, init, weights=None, max_iter=100):
    Y = [_as_2d(y) for y in Y]
    init = _as_2d(init)
    shape = init.shape

    def f(z):
        v, g = softdtw_objective(z.reshape(shape), Y, gamma, weights)
        return v, g.ravel()

    res = minimize(f, init.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter})
    return res.x.reshape(shape)


def subgradient_barycenter(Y, init, weights=None, max_iter=100, step0=1.0):
    Y = [_as_2d(y) for y in Y]
    x = _as_2d(init).copy()
    c = _weights(Y, weights)

    def obj_and_subgrad(z):
        v, g = 0.0, np.zeros_like(z)
        for ci, y in zip(c, Y):
            vi, gi = dtw_value_and_subgrad(z, y)
            v += ci * vi
            g += ci * gi
        return v, g

    value, g = obj_and_subgrad(x)
    best_x, best_v = x.copy(), value
    step = step0
    for _ in range(max_iter):
        gnorm2 = (g ** 2).sum()
        if gnorm2 == 0:
            break
        t = step
        for _ in range(20):
            x_new = x - t * g
            v_new = dtw_barycenter_loss(x_new, Y, weights)
            if v_new <= value - 1e-4 * t * gnorm2:
                break
            t *= 0.5
        else:
            break
        x = x_new
        value, g = obj_and_subgrad(x)
        step = min(2 * t, step0)
        if value < best_v:
            best_x, best_v = x.copy(), value
    return best_x


def dba_barycenter(Y, init, weights=None, max_iter=100):
    Y = [_as_2d(y) for y in Y]
    return dtw_barycenter_averaging_petitjean(
        Y, init_barycenter=_as_2d(init), max_iter=max_iter, tol=1e-12, weights=weights)


def euclidean_mean(Y):
    return np.mean([_as_2d(y) for y in Y], axis=0)
