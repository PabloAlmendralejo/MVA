import numpy as np
import torch
from numba import njit, prange

from .softdp import adtw_value_and_usage
from .core import sdtw_forward, sdtw_backward


@njit(parallel=True, cache=True)
def _batch_value_and_alignment(D, gamma, omega):
    B, n, m = D.shape
    values = np.empty(B)
    E = np.empty((B, n, m))
    for b in prange(B):
        if omega == 0.0:
            R = sdtw_forward(D[b], gamma)
            values[b] = R[n, m]
            E[b] = sdtw_backward(D[b], R, gamma)
        else:
            D_ = np.zeros((n + 1, m + 1))
            D_[1:, 1:] = D[b]
            R = np.empty((n + 1, m + 1))
            e = np.empty((n + 1, m + 1))
            values[b] = adtw_value_and_usage(D_, omega, gamma, R, e, E[b])
    return values, E


class SoftDTWFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, gamma, omega=0.0):
        D = torch.cdist(x, y) ** 2
        values, E = _batch_value_and_alignment(
            D.detach().cpu().double().numpy(), float(gamma), float(omega))
        E = torch.from_numpy(E).to(dtype=x.dtype, device=x.device)
        ctx.save_for_backward(x, y, E)
        return torch.from_numpy(values).to(dtype=x.dtype, device=x.device)

    @staticmethod
    def backward(ctx, grad_output):
        x, y, E = ctx.saved_tensors
        g = grad_output[:, None, None]
        grad_x = 2.0 * (E.sum(2, keepdim=True) * x - E @ y) * g
        grad_y = 2.0 * (E.sum(1).unsqueeze(-1) * y - E.transpose(1, 2) @ x) * g
        return grad_x, grad_y, None, None


class SoftDTWLoss(torch.nn.Module):

    def __init__(self, gamma=1.0, reduction="mean", omega=0.0):
        super().__init__()
        if gamma <= 0:
            raise ValueError("gamma must be > 0")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum' or 'none'")
        self.gamma, self.omega = gamma, omega
        self.reduction = reduction

    def forward(self, x, y):
        if x.dim() == 2:
            x, y = x.unsqueeze(-1), y.unsqueeze(-1)
        values = SoftDTWFunction.apply(x, y, self.gamma, self.omega)
        if self.reduction == "mean":
            return values.mean()
        if self.reduction == "sum":
            return values.sum()
        return values


def soft_dtw_torch_naive(x, y, gamma):
    D = torch.cdist(x, y) ** 2
    n, m = D.shape
    inf = torch.tensor(float("inf"), dtype=x.dtype)
    R = [[inf] * (m + 1) for _ in range(n + 1)]
    R[0][0] = torch.tensor(0.0, dtype=x.dtype)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            prev = torch.stack([R[i - 1][j - 1], R[i - 1][j], R[i][j - 1]])
            R[i][j] = D[i - 1, j - 1] - gamma * torch.logsumexp(-prev / gamma, 0)
    return R[n][m]
