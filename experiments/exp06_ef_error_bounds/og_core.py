"""Ядро вычислений для статьи 3.

Граф пространственного соседства вокселей (2.9), веса рёбер (2.11), (2.12),
функционал (2.38)-(2.42) при A_ab = 1{a != b}, точная минимизация при K = 2
минимальным разрезом, квадратичная непрерывная форма (2.47) при K = 2,
величина Psi (утверждение 2.15) и постоянная Липшица L_E (лемма 2.9).
Номера формул - по тексту докторской диссертации.
"""
import itertools
import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

INF = math.inf


# ---------------------------------------------------------------- граф (2.9)

def half_offsets(S):
    """Половина множества смещений S_26 или S_6: каждая пара соседей - один раз."""
    if S == 26:
        return [s for s in itertools.product((-1, 0, 1), repeat=3) if s > (0, 0, 0)]
    if S == 6:
        return [(0, 0, 1), (0, 1, 0), (1, 0, 0)]
    raise ValueError(S)


def full_offsets(S):
    h = half_offsets(S)
    return h + [tuple(-c for c in s) for s in h]


def pair_slices(shape, s):
    """Срезы массивов (i, j) для всех пар вокселей со смещением nu(j) - nu(i) = s."""
    si, sj = [], []
    for n, c in zip(shape, s):
        if c == 1:
            si.append(slice(0, n - 1)); sj.append(slice(1, n))
        elif c == -1:
            si.append(slice(1, n)); sj.append(slice(0, n - 1))
        else:
            si.append(slice(0, n)); sj.append(slice(0, n))
    return tuple(si), tuple(sj)


def edge_length(spacing, s):
    return math.sqrt(sum((d * c) ** 2 for d, c in zip(spacing, s)))


class Edges:
    """Рёбра графа (2.9): смещения из S с длиной d_ij <= rho (мм)."""

    def __init__(self, shape, spacing, S=26, rho=INF):
        self.shape = tuple(int(n) for n in shape)
        self.spacing = tuple(float(x) for x in spacing)
        self.S = S
        self.items = []
        for s in half_offsets(S):
            d = edge_length(self.spacing, s)
            if d > rho:
                continue
            si, sj = pair_slices(self.shape, s)
            if all(sl.stop - sl.start > 0 for sl in si):
                self.items.append((s, si, sj, d))

    def count(self):
        return int(sum(np.prod([sl.stop - sl.start for sl in si]) for _, si, _, _ in self.items))

    def lengths2(self):
        return sorted({round(d * d, 12) for _, _, _, d in self.items})


# ---------------------------------------------------------------- веса (2.11), (2.12)

def _gauss(t2, sigma):
    if sigma is None or sigma == INF:
        return 1.0
    return np.exp(-t2 / (2.0 * sigma * sigma))


def base_weights(I, edges, sigma_d=INF, sigma_I=INF, sigma_g=INF, g=None):
    """Базовые веса (2.11); sigma = INF означает множитель 1 (лемма 2.10)."""
    out = []
    for s, si, sj, d in edges.items:
        w = _gauss(d * d, sigma_d) * _gauss((I[si] - I[sj]) ** 2, sigma_I)
        if sigma_g not in (None, INF):
            w = w * _gauss(((g[si] + g[sj]) / 2.0) ** 2, sigma_g)
        out.append(np.broadcast_to(np.asarray(w, dtype=np.float64), I[si].shape).copy())
    return out


def class_weights(wb, P, edges, sigma_P=INF, mu_U=0.0):
    """Класс-ориентированные веса (2.12):
    w_ij^k = w_ij^b * exp(-(dP^k)^2 / (2 sigma_P^2)) * (1 + mu_U * Ubar_ij) / (1 + mu_U)."""
    K = P.shape[0]
    U = 1.0 - P.max(axis=0)
    out = []
    for w, (s, si, sj, d) in zip(wb, edges.items):
        fu = (1.0 + mu_U * 0.5 * (U[si] + U[sj])) / (1.0 + mu_U)
        st = np.empty((K,) + w.shape)
        for k in range(K):
            st[k] = w * _gauss((P[k][si] - P[k][sj]) ** 2, sigma_P) * fu
        out.append(st)
    return out


def L_omega(sigma_P, mu_U):
    """Постоянная Липшица класс-ориентированного веса по P, формула (2.14)."""
    a = 0.0 if sigma_P in (None, INF) else 2.0 / (sigma_P * math.sqrt(math.e))
    return a + mu_U / (1.0 + mu_U)


# ---------------------------------------------------------------- функционал (2.42)

def energy(u, D, Wk, edges, A, lam):
    """E_OG(u) = E_op + lam * E_gr (мягких отношений и связности нет).
    D: (K,)+shape, Wk: класс-ориентированные веса по рёбрам, A: (K,K)."""
    un = float(np.take_along_axis(D, u[None], 0).sum())
    pr = 0.0
    for st, (s, si, sj, d) in zip(Wk, edges.items):
        a = u[si]; b = u[sj]
        wa = np.take_along_axis(st, a[None], 0)[0]
        wb = np.take_along_axis(st, b[None], 0)[0]
        pr += float((A[a, b] * 0.5 * (wa + wb)).sum())
    return un + lam * pr, un, pr


def potts2_pair_weights(Wk, lam, a01=1.0):
    """Вес ребра при разных метках для K = 2: lam * A_01 * (w^0 + w^1) / 2."""
    return [lam * a01 * 0.5 * (st[0] + st[1]) for st in Wk]


def pair_energy_potts(u, pair_w, edges):
    tot = 0.0
    for w, (s, si, sj, d) in zip(pair_w, edges.items):
        tot += float((w * (u[si] != u[sj])).sum())
    return tot


def mincut_potts2(D, pair_w, edges):
    """Точный минимум sum_i D_i(u_i) + sum_ij w_ij 1{u_i != u_j} при K = 2, w >= 0.
    Возвращает разметку и минимальное значение."""
    import maxflow
    shape = D.shape[1:]
    g = maxflow.Graph[float]()
    nodes = g.add_grid_nodes(shape)
    for w, (s, si, sj, d) in zip(pair_w, edges.items):
        W = np.zeros(shape)
        W[si] = w
        st = np.zeros((3, 3, 3))
        st[s[0] + 1, s[1] + 1, s[2] + 1] = 1.0
        g.add_grid_edges(nodes, weights=W, structure=st, symmetric=True)
    m = np.minimum(D[0], D[1])
    # узел в стоке -> метка 1, оплачивается ребро от истока (D1 - m)
    g.add_grid_tedges(nodes, D[1] - m, D[0] - m)
    flow = g.maxflow()
    u = g.get_grid_segments(nodes).astype(np.int64)
    return u, float(flow + m.sum())


# ---------------------------------------------------------------- квадратичная форма (2.47), K = 2

def quadratic_k2(Wk, edges, shape, fixed, s_fixed, Ddiff=None, lam=1.0):
    """Минимум формы (2.47) при K = 2 с условиями Дирихле.
    При y^1 = s, y^0 = 1 - s форма равна sum (D^1 - D^0) s + lam/2 sum (w^0 + w^1)(s_i - s_j)^2 + const.
    fixed - маска опорных вокселей, s_fixed - значения s на всём массиве (используются на fixed)."""
    N = int(np.prod(shape))
    idx = np.arange(N).reshape(shape)
    rows, cols, vals = [], [], []
    deg = np.zeros(N)
    for st, (s, si, sj, d) in zip(Wk, edges.items):
        w = lam * (st[0] + st[1]).ravel()
        i = idx[si].ravel(); j = idx[sj].ravel()
        rows += [i, j]; cols += [j, i]; vals += [-w, -w]
        np.add.at(deg, i, w); np.add.at(deg, j, w)
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    H = H + sp.diags(deg)
    f = fixed.ravel(); fr = ~f
    sf = s_fixed.ravel()[f].astype(np.float64)
    rhs = -(H[fr][:, f] @ sf)
    if Ddiff is not None:
        rhs = rhs - Ddiff.ravel()[fr]
    x = spla.spsolve(H[fr][:, fr].tocsc(), rhs)
    out = np.empty(N)
    out[f] = sf; out[fr] = x
    return out.reshape(shape)


# ---------------------------------------------------------------- Psi (утверждение 2.15)

def psi(lengths2):
    """Наименьший по sigma_d размах ln(w^b / w^BJ) по рёбрам с квадратами длин lengths2.
    h(x) = ln(sqrt(x)) - t x, t = 1 / (2 sigma_d^2) >= 0; размах выпукл и кусочно-линеен по t,
    минимум достигается при t = 0 или в точке пересечения двух прямых h.
    Возвращает (Psi, sigma_d, c): при sigma_d отношение (w^b / c) / w^BJ лежит в [e^{-Psi/2}, e^{Psi/2}]."""
    x = np.array(sorted(set(lengths2)), dtype=np.float64)
    if len(x) == 1:
        return 0.0, INF, float(math.sqrt(x[0]))
    ts = [0.0]
    for a, b in itertools.combinations(x, 2):
        ts.append(0.5 * math.log(b / a) / (b - a))
    best = None
    for t in ts:
        h = 0.5 * np.log(x) - t * x
        sp_ = float(h.max() - h.min())
        if best is None or sp_ < best[0] - 1e-15:
            best = (sp_, t, h)
    sp_, t, h = best
    c = math.exp(0.5 * (h.max() + h.min()))
    sigma_d = INF if t == 0.0 else math.sqrt(1.0 / (2.0 * t))
    return sp_, sigma_d, c


def psi_bound_258(spacing):
    """Нижняя граница (2.58) для 26-окрестности; берётся наибольшая по перестановкам осей."""
    best = 0.0
    for a, b, c in itertools.permutations([float(x) for x in spacing]):
        x1, x2, x3 = a * a, a * a + b * b, a * a + b * b + c * c
        th = c * c / (b * b + c * c)
        v = 0.5 * math.log(x2) - th * 0.5 * math.log(x1) - (1 - th) * 0.5 * math.log(x3)
        best = max(best, v)
    return best


def sigma_d_star(spacing):
    """Формула (2.57) при delta_1 = delta_2 = delta_par, S = S_6."""
    dpar, d3 = float(spacing[0]), float(spacing[2])
    if abs(d3 - dpar) < 1e-12:
        return INF, dpar
    s2 = (d3 * d3 - dpar * dpar) / (2.0 * math.log(d3 / dpar))
    return math.sqrt(s2), dpar * math.exp(-dpar * dpar / (2.0 * s2))


# ---------------------------------------------------------------- прочее

def dice(a, b):
    a = a.astype(bool); b = b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def sigma_I_estimate(I, edges6):
    """sigma_I^2 = среднее (dI)^2 по рёбрам 6-окрестности."""
    tot, n = 0.0, 0
    for s, si, sj, d in edges6.items:
        dI = I[si] - I[sj]
        tot += float((dI * dI).sum()); n += dI.size
    return math.sqrt(tot / max(n, 1)) if tot > 0 else 1.0
