"""Непрерывная форма релаксации (5.20) с симметричным оператором (5.19) в плоскости среза (PyTorch).

Слой применяется к каждому срезу: Ω - воксели среза, ℰ_ρ - 8-соседство в плоскости.
Веса: ω^(b)_ij = exp(-(I_i - I_j)^2 / (2 σ_I^2)), ω^k_ij = ω^(b)_ij exp(-(P_i^k - P_j^k)^2 / (2 σ_P^2)) f_U,
f_U = (1 + μ_U (U_i + U_j) / 2) / (1 + μ_U) (как в (2.12)), ω̄^kl_ij = (ω^k_ij + ω^l_ij) / 2 (2.18),
c_ω = max_i Σ_j ω^(b)_ij по срезу. Поле P для весов - без градиента (подраздел 5.3.3).
"""
import math

import torch
import torch.nn.functional as Fn

OFF2 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
EPS = 1e-3


def heart_A(a_forb=2.0, device="cpu"):
    """Матрица совместимости графа сердца: 1 для различных классов, конечное A_зап для пары (ЛЖ, ПЖ)."""
    A = torch.ones(4, 4, device=device)
    A.fill_diagonal_(0.0)
    A[1, 3] = A[3, 1] = a_forb
    return A


def A_inf(A):
    return float(A.sum(1).max())


def _shift(X, dx, dy):
    H, W = X.shape[-2:]
    Xp = Fn.pad(X, (1, 1, 1, 1))
    return Xp[..., 1 + dx:1 + dx + H, 1 + dy:1 + dy + W]


class Operator:
    """𝔐 (5.19) для пакета срезов: In (B, H, W), P (B, K, H, W)."""

    def __init__(self, In, P, A, sigma_I=0.1, sigma_P=0.3, mu_U=1.0):
        with torch.no_grad():
            self.A = A
            ones = torch.ones_like(In)
            U = 1.0 - P.max(1).values
            self.w = []
            wsum = torch.zeros_like(In)
            for dx, dy in OFF2:
                valid = _shift(ones, dx, dy)
                wb = torch.exp(-(In - _shift(In, dx, dy)) ** 2 / (2 * sigma_I ** 2)) * valid
                fu = (1.0 + mu_U * 0.5 * (U + _shift(U, dx, dy))) / (1.0 + mu_U)
                wk = wb[:, None] * torch.exp(-(P - _shift(P, dx, dy)) ** 2 / (2 * sigma_P ** 2)) * fu[:, None]
                self.w.append(wk)
                wsum = wsum + wb
            self.c = wsum.flatten(1).max(1).values.clamp_min(1e-12)[:, None, None, None]

    def apply(self, y):
        out = torch.zeros_like(y)
        for o, (dx, dy) in enumerate(OFF2):
            yn = _shift(y, dx, dy)
            wk = self.w[o]
            out = out + 0.5 * (wk * torch.einsum("kl,blhw->bkhw", self.A, yn)
                               + torch.einsum("kl,blhw->bkhw", self.A, wk * yn))
        return out / self.c

    def norm2(self, iters=30, seed=0):
        """‖𝔐‖₂ по срезам степенным методом (𝔐 симметрична и неотрицательна)."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        v = torch.rand(self.w[0].shape, generator=g, dtype=self.w[0].dtype if self.w[0].dtype == torch.float64 else torch.float32).to(self.w[0].device)
        lam = torch.zeros(v.shape[0], device=v.device)
        for _ in range(iters):
            mv = self.apply(v)
            lam = mv.flatten(1).norm(dim=1) / v.flatten(1).norm(dim=1).clamp_min(1e-30)
            v = mv / mv.flatten(1).norm(dim=1).clamp_min(1e-30)[:, None, None, None]
        return lam


def F_T(y, D, op, lam, T):
    return torch.softmax(-(D + lam * op.apply(y)) / T, dim=1)


def solve(D, op, lam, T, y0=None, tol=1e-4, maxit=60):
    """Итерации y <- F_T(y) до max|Δy| < tol (δ_сл). Возвращает (y, число итераций, последняя max|Δy|)."""
    with torch.no_grad():
        y = torch.softmax(-D / T, dim=1) if y0 is None else y0
        d = float("inf")
        for t in range(1, maxit + 1):
            yn = F_T(y, D, op, lam, T)
            d = float((yn - y).abs().max())
            y = yn
            if d < tol:
                break
    return y, t, d


def deq(D, op, lam, T, tol=1e-4, maxit=60, btol=1e-4, bmaxit=60, stats=None):
    """Неподвижная точка с обратным проходом по (5.24): ξ = J_F^T ξ + ∇_y E (итерации, (5.25));
    остановка обратных итераций по относительному изменению max|Δξ| < btol max|∇_y E|."""
    y, it, d = solve(D.detach(), op, lam.detach() if torch.is_tensor(lam) else lam, T, tol=tol, maxit=maxit)
    if stats is not None:
        stats["fwd_it"] = it
    z = F_T(y, D, op, lam, T)
    if z.requires_grad:
        z0 = z.detach().requires_grad_()
        f0 = F_T(z0, D.detach(), op, lam.detach() if torch.is_tensor(lam) else lam, T)

        def hook(g):
            xi = g
            for m in range(bmaxit):
                xn = torch.autograd.grad(f0, z0, xi, retain_graph=True)[0] + g
                if float((xn - xi).abs().max()) < btol * float(g.abs().max()):
                    xi = xn
                    break
                xi = xn
            if stats is not None:
                stats["bwd_it"] = m + 1
            return xi
        z.register_hook(hook)
    return z


def project_lam(lam, T, A, LF_max):
    """Проекция (5.26)."""
    return min(lam, 2.0 * T * LF_max / A_inf(A))


def cost(P):
    return -torch.log(P + EPS)
