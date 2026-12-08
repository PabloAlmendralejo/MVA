"""Shared Sinkhorn solver. Owner: person A.

This is the only piece of code the three parts share, so the *signature* is fixed
and the implementation is A's job. Convention:

    apply_K(v)[i] == sum_j K[i,j] * a[j] * v[j]

i.e. a function that applies the kernel to v, area weights included. `a` are the area
weights (cell size on a grid, lumped vertex areas on a mesh). Each kernel module only
has to provide its own apply_K and a.

Please don't change these signatures without telling the group.
"""
import numpy as np
from scipy.optimize import newton

def sinkhorn(mu0, mu1, apply_K, a, gamma, n_iter=1000, tol=1e-6):
    v = np.ones(len(mu0))
    w = np.ones(len(mu1))

    for _ in range(n_iter):
        v = mu0 / apply_K(w)
        w = mu1 / apply_K(v)

        error = np.sum(a * np.abs(v * apply_K(w) - mu0))
        if error < tol:
            break

    p0, p1 = mu0 > 0, mu1 > 0
    dist2 = gamma * (np.sum(a[p0] * mu0[p0] * np.log(v[p0]))
                     + np.sum(a[p1] * mu1[p1] * np.log(w[p1])))
    return dist2, v, w

def entropy(mu, a):
    m = mu > 0  # 0 log 0 = 0
    return -np.sum(a[m]*mu[m]*np.log(mu[m]))

def compute_entropic_sharpening(mu, H0,  a):
    f = lambda beta : a.T@(mu**beta) + entropy(mu**beta, a)- H0 -1
    m = mu > 0
    df = lambda beta : -beta * np.sum(a[m] * mu[m]**beta * np.log(mu[m])**2)  # f'(beta) <= 0
    if f(1) > 0 :
        # f is non-increasing, f(1) > 0 => root above 1
        try :
            beta = newton(f, 1, fprime=df)
        except RuntimeError :
            beta = 1
        beta = beta if beta > 0 else 1
    else :
        beta = 1
    return mu**beta
    


def barycenter(mus, alphas, apply_K, a, entropic_sharpening = True, n_iter=500):
    """Wasserstein barycenter with weights `alphas` via iterated Bregman projections
    (Algorithm 2 of Solomon et al. 2015). Returns the barycentric density."""
    k = mus.shape[0]
    v = np.ones_like(mus)
    w = np.ones_like(mus)
    d = np.ones_like(mus)

    if entropic_sharpening : 
        H0 = max([entropy(mus[i,:], a) for i in range(k)])

    for _ in range(n_iter): 
        mu = np.ones_like(mus[0])
        for i in range(k):
            # Project onto C_1
            w[i, :] = mus[i,:] / apply_K(v[i, :])
            d[i,:] = v[i,:] * apply_K(w[i,:])
            mu = mu * d[i, :]**alphas[i]

        # Entropic sharpening
        if entropic_sharpening : 
            mu = compute_entropic_sharpening(mu, H0, a)

        # Project onto C_2
        for i in range(k) : 
            v[i,:] = v[i,:] * mu / np.maximum(d[i,:], 1e-300)
    return mu
        

