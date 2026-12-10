"""Модель без эталонной разметки цели: оператор принадлежности (2.6), стоимости (2.38), веса (2.12).

Признаки класса k ∈ {ЛЖ, миокард ЛЖ, ПЖ}: интенсивностный признак eta (трапеция Д.1 с a_k, c_k, delta)
и поле пространственной согласованности varpi (гауссова функция нормированных координат области интереса
с z̄_k, Σ_k, оценёнными по разметке источника - структурные параметры, переносятся без изменений).
P_i^k ∝ exp(beta_eta * eta + beta_w * varpi), фон: beta_0 = 0, b_0 - постоянная (подраздел 2.1.3).

Θ_д эксперимента: a_ЛЖ, c_ЛЖ, a_МЛЖ, c_МЛЖ, a_ПЖ, c_ПЖ, delta (общая ширина зоны), sigma_I, lam_gr.
sigma_P, mu_U, eps, lam_con, beta, b_0 - из Θ_стр (не идентифицируются; ограничение эксперимента).
"""
import math

import numpy as np

import data8 as d8
import data10 as dio

NAMES = ["a_LV", "c_LV", "a_MYO", "c_MYO", "a_RV", "c_RV", "delta", "sigma_I", "lam_gr"]
LIN = [True, True, True, True, True, True, False, False, False]      # (5.13): линейные / логарифмические
SCALE = {"a": 1, "c": 1, "delta": 1, "sigma_I": 1, "lam_gr": 0}      # 1 - умножается на a_шк по (5.12)

STRUCT = {"beta_eta": 6.0, "beta_w": 6.0, "b0": 4.0, "eps": 1e-3, "sigma_P": 0.3, "mu_U": 1.0,
          "lam_con": 1.0}


def box_default():
    lo = np.array([-0.2, -0.2, -0.2, -0.2, -0.2, -0.2, 0.02, 0.01, 0.05])
    hi = np.array([1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 0.5, 1.0, 5.0])
    return lo, hi


# ------------------------------------------------------------------ нормировка интенсивности (θ_н)

def normalize(I, mode, s_fix=None):
    """pct - процентили 1 и 99 в области интереса (МРТ, таблица 2.1): инвариантна к аффинной замене шкалы;
    fixed - деление на постоянную s_fix источника: аффинная замена шкалы сохраняется (для проверки теоремы 5.1)."""
    if mode == "pct":
        lo, hi = np.percentile(I, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        return np.clip((I - lo) / (hi - lo), 0.0, 1.0)
    if mode == "fixed":
        return I / s_fix
    raise ValueError(mode)


# ------------------------------------------------------------------ признаки

def zcoords(shape):
    ax = [np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1) for n in shape]
    return np.stack(np.meshgrid(*ax, indexing="ij"))


def spatial_prior(vols):
    """z̄_k, Σ_k по разметке источника (структурные параметры)."""
    pts = {k: [] for k in (dio.LV, dio.MYO, dio.RV)}
    for V in vols:
        Z = zcoords(V["gt"].shape)
        for k in pts:
            m = V["gt"] == k
            pts[k].append(Z[:, m].T)
    pr = {}
    for k, lst in pts.items():
        X = np.concatenate(lst)
        mu = X.mean(0)
        S = np.cov(X.T) + 1e-3 * np.eye(3)
        pr[k] = (mu, np.linalg.inv(S))
    return pr


def eta(I, a, c, delta):
    return np.clip(np.minimum((I - a + delta) / delta, (c + delta - I) / delta), 0.0, 1.0)


def field(In, theta, prior):
    """Поле P (K, ...) по (2.6) без разметки."""
    a = theta[[0, 2, 4]]; c = theta[[1, 3, 5]]; delta = theta[6]
    Z = zcoords(In.shape)
    logit = np.empty((dio.K,) + In.shape)
    logit[0] = STRUCT["b0"]
    for j, k in enumerate((dio.LV, dio.MYO, dio.RV)):
        mu, Si = prior[k]
        dz = Z - mu[:, None, None, None]
        q = np.einsum("a...,ab,b...->...", dz, Si, dz)
        w = np.exp(-0.5 * q)
        logit[k] = STRUCT["beta_eta"] * eta(In, a[j], c[j], delta) + STRUCT["beta_w"] * w
    logit -= logit.max(0, keepdims=True)
    P = np.exp(logit)
    P /= P.sum(0, keepdims=True)
    return P


def representation(In, spacing, theta, prior):
    """Операторное представление: P, D (2.38), W (2.12)."""
    P = field(In, theta, prior)
    D = -np.log(P + STRUCT["eps"])
    W = d8.weights(In, P, spacing, theta[7], sigma_P=STRUCT["sigma_P"], mu_U=STRUCT["mu_U"])
    return P, D, W


# ------------------------------------------------------------------ нормированные координаты (5.13) и ℋ_шк (5.12)

def to_unit(theta, lo, hi):
    x = np.empty_like(theta)
    for j in range(theta.size):
        if LIN[j]:
            x[j] = (theta[j] - lo[j]) / (hi[j] - lo[j])
        else:
            x[j] = math.log(theta[j] / lo[j]) / math.log(hi[j] / lo[j])
    return x


def from_unit(x, lo, hi):
    th = np.empty_like(x)
    for j in range(x.size):
        if LIN[j]:
            th[j] = lo[j] + x[j] * (hi[j] - lo[j])
        else:
            th[j] = lo[j] * math.exp(x[j] * math.log(hi[j] / lo[j]))
    return th


def box_around(theta, lo, hi, r_lin=0.15, r_log=2.0):
    """Параллелепипед Π_Θ профиля - окрестность Θ_д^ист: a_k, c_k ± min(r_lin, 0,4 (c_k - a_k))
    (сохраняется a_k < c_k во всём Π_Θ), параметры масштаба и веса - [θ / r_log, θ r_log];
    пересечение с общими границами lo, hi."""
    l, h = theta.copy(), theta.copy()
    for j in range(3):
        a, c = theta[2 * j], theta[2 * j + 1]
        w = min(r_lin, 0.4 * max(c - a, 1e-3))
        l[2 * j], h[2 * j] = a - w, a + w
        l[2 * j + 1], h[2 * j + 1] = c - w, c + w
    for j in range(6, 9):
        l[j], h[j] = theta[j] / r_log, theta[j] * r_log
    return np.maximum(l, lo), np.minimum(h, hi)


def H(theta, a, b):
    """Преобразование (5.12): a_k, c_k -> a a_k + b; delta, sigma_I -> a ·; lam_gr без изменений."""
    t = theta.copy()
    t[:6] = a * theta[:6] + b
    t[6] = a * theta[6]
    t[7] = a * theta[7]
    return t


def H_box(lo, hi, a, b):
    return H(lo, a, b), H(hi, a, b)
