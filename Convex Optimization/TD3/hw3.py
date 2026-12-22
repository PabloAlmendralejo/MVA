import numpy as np
import matplotlib.pyplot as plt


def centering_step(Q, p, A, b, t, v0, eps, alpha=0.1, beta=0.5):
    def phi(v):
        if np.any(A @ v >= b):
            return np.inf
        return t * (v @ Q @ v + p @ v) - np.sum(np.log(b - A @ v))

    v = v0
    seq = [v]
    for _ in range(100):
        s = b - A @ v
        g = t * (2 * Q @ v + p) + A.T @ (1 / s)
        H = 2 * t * Q + A.T @ ((1 / s**2)[:, None] * A)
        dv = -np.linalg.solve(H, g)
        dec = -g @ dv
        if dec / 2 <= eps:
            break
        tau = 1
        while phi(v + tau * dv) > phi(v) - alpha * tau * dec:
            tau *= beta
        v = v + tau * dv
        seq.append(v)
    return seq


def barr_method(Q, p, A, b, v0, eps, mu=15):
    m = len(b)
    t = 1
    seq, ts = [v0], [t]
    while True:
        new = centering_step(Q, p, A, b, t, seq[-1], 1e-9)[1:]
        seq += new
        ts += [t] * len(new)
        if m / t <= eps:
            return seq, ts
        t *= mu


def ista(X, y, lam, iters=100000):
    L = np.linalg.norm(X, 2) ** 2
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        z = w - X.T @ (X @ w - y) / L
        w = np.sign(z) * np.maximum(np.abs(z) - lam / L, 0)
    return w


def main():
    rng = np.random.default_rng(0)
    n, d, lam, eps = 50, 100, 10, 1e-6
    X = rng.standard_normal((n, d))
    w_true = np.zeros(d)
    w_true[:5] = 3 * rng.standard_normal(5)
    y = X @ w_true + 0.1 * rng.standard_normal(n)

    Q, p = 0.5 * np.eye(n), y
    A, b = np.vstack([X.T, -X.T]), lam * np.ones(2 * d)
    v0 = np.zeros(n)
    f = lambda v: v @ Q @ v + p @ v

    w_ref = ista(X, y, lam)
    mus = [2, 15, 50, 100, 500]
    runs = {mu: barr_method(Q, p, A, b, v0, eps, mu) for mu in mus}
    fstar = min(f(seq[-1]) for seq, _ in runs.values())

    plt.figure(figsize=(11, 4))
    for mu, (seq, ts) in runs.items():
        gap = [max(f(v) - fstar, 1e-16) for v in seq]
        plt.subplot(1, 2, 1)
        plt.semilogy(2 * d / np.array(ts), label=f"mu={mu}")
        plt.subplot(1, 2, 2)
        plt.semilogy(gap, label=f"mu={mu}")
    for k, title in enumerate(["Precision criterion m/t", "Gap f(v_t) - f*"]):
        plt.subplot(1, 2, k + 1)
        plt.title(title)
        plt.xlabel("cumulative Newton iterations")
        plt.legend()
    plt.tight_layout()
    plt.savefig("gap_vs_mu.pdf")

    for mu, (seq, ts) in runs.items():
        mult = 1 / (ts[-1] * (b - A @ seq[-1]))
        w = -(mult[:d] - mult[d:])
        print(mu, len(set(ts)), len(seq) - 1, np.linalg.norm(w - w_ref), np.sum(np.abs(w) > 1e-4))

    mus2 = [2, 3, 5, 10, 15, 30, 50, 100, 200, 500, 1000]
    total = [len(barr_method(Q, p, A, b, v0, eps, mu)[0]) - 1 for mu in mus2]
    plt.figure(figsize=(5, 3.5))
    plt.semilogx(mus2, total, "o-")
    plt.xlabel("mu")
    plt.ylabel("total Newton iterations")
    plt.tight_layout()
    plt.savefig("newton_vs_mu.pdf")

    seq, ts = runs[15]
    mult = 1 / (ts[-1] * (b - A @ seq[-1]))
    plt.figure(figsize=(7, 3.5))
    plt.stem(w_ref, linefmt="C0-", markerfmt="C0o", basefmt=" ", label="ISTA")
    plt.plot(-(mult[:d] - mult[d:]), "rx", label="barrier (mu=15)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("w_recovered.pdf")


if __name__ == "__main__":
    main()
