"""Данные, поля принадлежности, веса рёбер, графы отношений и начальное приближение к статье 8.

Классы сердца: 0 - фон, 1 - ЛЖ, 2 - миокард ЛЖ, 3 - ПЖ (ACDC: 3 - ЛЖ, 2 - миокард ЛЖ, 1 - ПЖ).
"""
import glob
import itertools
import math
import os

import numpy as np
from scipy import ndimage as ndi

import og8_core as C

ST26 = np.ones((3, 3, 3), bool)
LV, MYO, RV = 1, 2, 3


# ------------------------------------------------------------------ перечень исследований

def list_acdc(root):
    paths = sorted(glob.glob(os.path.join(root, "**", "*_gt.nii*"), recursive=True))
    out, seen = [], set()
    for p in paths:
        base = os.path.basename(p)
        if "frame" not in base.lower():
            continue
        stem = p[: p.rfind("_gt.nii")]
        img = next((stem + ext for ext in (".nii.gz", ".nii") if os.path.exists(stem + ext)), None)
        cid = os.path.basename(stem)
        if img and cid not in seen:
            seen.add(cid)
            out.append({"dataset": "ACDC", "id": cid, "image": img, "label": p})
    return out


SYN_OBJECTS = ["heart", "kidney", "layers4", "layers6", "shells3", "shells5"]
SYN_SPACINGS = {"iso": (1.0, 1.0, 1.0), "tri": (0.7, 1.0, 2.5)}
SYN_NOISE = [0.08, 0.16]


def list_synthetic():
    out = []
    for obj in SYN_OBJECTS:
        for sname, sp in SYN_SPACINGS.items():
            for nz in SYN_NOISE:
                out.append({"dataset": "SYNTH", "id": f"{obj}_{sname}_n{int(round(nz * 100)):02d}",
                            "object": obj, "spacing": sp, "noise": nz})
    return out


# ------------------------------------------------------------------ загрузка ACDC

def _normalize(I):
    lo, hi = np.percentile(I, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((I - lo) / (hi - lo), 0.0, 1.0)


def _bbox(mask, margin):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def _downsample(I, L, spacing, max_vox, K):
    """Уменьшение в плоскости среза (оси 0, 1) усреднением блоков f x f; метка блока - наиболее частая."""
    n = I.size
    if max_vox is None or n <= max_vox:
        return I, L, spacing, 1
    f = int(math.ceil(math.sqrt(n / max_vox)))
    sh = [(I.shape[0] // f) * f, (I.shape[1] // f) * f, I.shape[2]]
    I = I[:sh[0], :sh[1], :]
    L = L[:sh[0], :sh[1], :]
    new = (sh[0] // f, f, sh[1] // f, f, sh[2])
    I = I.reshape(new).mean(axis=(1, 3))
    oh = np.stack([(L == k).reshape(new).mean(axis=(1, 3)) for k in range(K)])
    L = oh.argmax(0)
    return I, L, (spacing[0] * f, spacing[1] * f, spacing[2]), f


def load_acdc(case, margin=5, max_vox=400_000):
    import nibabel as nib
    img = nib.load(case["image"])
    I = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float64)
    G = np.rint(np.asarray(nib.load(case["label"]).get_fdata(dtype=np.float32))).astype(np.int64)
    if I.ndim == 4:
        I = I[..., 0]
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    L = np.zeros_like(G)
    L[G == 3] = LV; L[G == 2] = MYO; L[G == 1] = RV
    if not ((L == LV).any() and (L == MYO).any() and (L == RV).any()):
        return None
    box = _bbox(L > 0, margin)
    I = I[box]; L = L[box]
    I, L, spacing, f = _downsample(I, L, spacing, max_vox, 4)
    return {"I": _normalize(I), "gt": L.astype(np.int64), "spacing": spacing, "factor": f}


# ------------------------------------------------------------------ поля принадлежности

def hist_field(I, gt, K, bins=64, alpha=1.0):
    """P по (2.6) с признаком ln f_k (гистограммы интенсивности классов эталонной разметки), beta_k = 1, b_k = 0.
    Проверка свойств метода, а не качества сегментации: поле строится по эталону исследования."""
    idx = np.clip((I * bins).astype(int), 0, bins - 1)
    logf = np.empty((K,) + I.shape)
    for k in range(K):
        cnt = np.bincount(idx[gt == k].ravel(), minlength=bins).astype(np.float64) + alpha
        logf[k] = np.log(cnt / cnt.sum() * bins)[idx]
    mx = logf.max(0)
    P = np.exp(logf - mx)
    P /= P.sum(0, keepdims=True)
    return P


def weights(I, P, spacing, sigma_I, sigma_d=math.inf, sigma_P=0.3, mu_U=1.0):
    """Класс-ориентированные веса (2.12) для 26 смещений: W[o, k, x, y, z] - вес ребра (i, i + s_o)."""
    K = P.shape[0]
    n = I.shape
    U = 1.0 - P.max(0)
    W = np.zeros((26, K) + n)
    for o, s in enumerate(C.OFFS):
        d2 = sum((sp * c) ** 2 for sp, c in zip(spacing, s))
        si, sj = _pair_slices(n, s)
        wd = 1.0 if math.isinf(sigma_d) else math.exp(-d2 / (2 * sigma_d ** 2))
        wb = wd * np.exp(-(I[si] - I[sj]) ** 2 / (2 * sigma_I ** 2))
        fu = (1.0 + mu_U * 0.5 * (U[si] + U[sj])) / (1.0 + mu_U)
        for k in range(K):
            W[o, k][si] = wb * np.exp(-(P[k][si] - P[k][sj]) ** 2 / (2 * sigma_P ** 2)) * fu
    return W


def _pair_slices(n, s):
    si, sj = [], []
    for c, m in zip(s, n):
        if c == 1:
            si.append(slice(0, m - 1)); sj.append(slice(1, m))
        elif c == -1:
            si.append(slice(1, m)); sj.append(slice(0, m - 1))
        else:
            si.append(slice(0, m)); sj.append(slice(0, m))
    return tuple(si), tuple(sj)


def sigma_I_estimate(I):
    """sigma_I^2 - среднее (dI)^2 по рёбрам 6-окрестности (как в og_exp3)."""
    tot, cnt = 0.0, 0
    for ax in range(3):
        d = np.diff(I, axis=ax)
        tot += float((d * d).sum()); cnt += d.size
    return math.sqrt(tot / max(cnt, 1)) or 1.0


def edge_lists(W, n, rel, ordflag):
    """Рёбра графа (2.9) при S_26, rho = inf (каждое ребро один раз), их веса, признаки S_отн и E_A."""
    K = W.shape[1]
    idx = np.arange(int(np.prod(n))).reshape(n)
    ei, ej, we, er, eo = [], [], [], [], []
    for o, s in enumerate(C.OFFS):
        if tuple(s) < (0, 0, 0):
            continue
        si, sj = _pair_slices(n, s)
        if any(sl.stop - sl.start <= 0 for sl in si):
            continue
        ei.append(idx[si].ravel()); ej.append(idx[sj].ravel())
        we.append(np.stack([W[o, k][si].ravel() for k in range(K)], 1))
        m = idx[si].size
        er.append(np.full(m, 1 if rel[o] else 0, np.int64))
        eo.append(np.full(m, 1 if (ordflag and tuple(s) == (1, 0, 0)) else 0, np.int64))
    return (np.concatenate(ei).astype(np.int64), np.concatenate(ej).astype(np.int64),
            np.ascontiguousarray(np.concatenate(we)), np.concatenate(er), np.concatenate(eo))


# ------------------------------------------------------------------ графы отношений

def rel_offsets(spacing):
    """S_отн (решение Р63): при шаге между срезами не меньше удвоенного наименьшего шага в плоскости -
    смещения в плоскости среза, иначе S_26."""
    sp = np.asarray(spacing, float)
    a = int(np.argmax(sp))
    others = np.delete(sp, a)
    if sp[a] >= 2.0 * others.min():
        return np.array([s[a] == 0 for s in C.OFFS]), a
    return np.ones(26, bool), None


def heart_graph(spacing, lam_con=1.0):
    """Конфигурация статьи 7 (Р65): миокард ЛЖ ⊃ ЛЖ с выходом в фон и раздельность ЛЖ - ПЖ (жёсткие,
    запрещённая пара (ЛЖ, ПЖ) на S_отн), обязательная смежность миокарда ЛЖ с ЛЖ и ПЖ (жёсткая),
    связность ЛЖ, миокарда ЛЖ, ПЖ - мягкая (lam_con, w_k = 1)."""
    K = 4
    rel, sa = rel_offsets(spacing)
    A = np.ones((K, K)); np.fill_diagonal(A, 0)
    F = np.zeros((K, K), bool); F[LV, RV] = F[RV, LV] = True
    g = C.Graph(K, A, F, rel, adj_pairs=[(MYO, LV), (MYO, RV)], wcon=[0, 1, 1, 1], lam_con=lam_con)
    g.kind, g.slice_axis = "heart", sa
    return g


def shells_graph(K, spacing):
    rel, sa = rel_offsets(spacing)
    A = np.ones((K, K)); np.fill_diagonal(A, 0)
    F = np.zeros((K, K), bool)
    for a in range(K):
        for b in range(K):
            F[a, b] = abs(a - b) >= 2
    topo = []
    for k in range(1, K):
        m = np.zeros(K, bool); m[k] = True; topo.append(m)
        if k < K - 1:
            m = np.zeros(K, bool); m[k:] = True; topo.append(m)
    g = C.Graph(K, A, F, rel, topo=np.array(topo))
    g.kind, g.slice_axis = "shells", sa
    return g


def kidney_graph(spacing):
    K = 4
    rel, sa = rel_offsets(spacing)
    A = np.ones((K, K)); np.fill_diagonal(A, 0)
    F = np.zeros((K, K), bool)
    for a, b in [(2, 0), (3, 0), (2, 3)]:
        F[a, b] = F[b, a] = True
    topo = []
    for k in (1, 2, 3):
        m = np.zeros(K, bool); m[k] = True; topo.append(m)
    m = np.zeros(K, bool); m[1:] = True; topo.append(m)
    g = C.Graph(K, A, F, rel, topo=np.array(topo))
    g.kind, g.slice_axis = "kidney", sa
    return g


def layers_graph(K, spacing):
    rel, sa = rel_offsets(spacing)
    A = np.ones((K, K)); np.fill_diagonal(A, 0)
    g = C.Graph(K, A, np.zeros((K, K), bool), rel, ordflag=True, presence=True)
    g.kind, g.slice_axis = "layers", sa
    return g


def potts2_graph():
    A = np.ones((2, 2)); np.fill_diagonal(A, 0)
    g = C.Graph(2, A, np.zeros((2, 2), bool), np.ones(26, bool))
    g.kind, g.slice_axis = "potts2", None
    return g


# ------------------------------------------------------------------ синтетические фантомы (координаты в вокселях)

def _grid(n):
    return np.meshgrid(*[np.arange(n, dtype=float)] * 3, indexing="ij")


def _ell(X, Y, Z, c, r):
    return ((X - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2 + ((Z - c[2]) / r[2]) ** 2 <= 1.0


def phantom(obj, n=32):
    X, Y, Z = _grid(n)
    gt = np.zeros((n,) * 3, np.int64)
    if obj == "heart":
        lv = _ell(X, Y, Z, (16, 13, 16), (6.5, 5.5, 9)) & (Z <= 24)
        outer = _ell(X, Y, Z, (16, 13, 16), (9.5, 8.5, 12))
        myo = outer & ~lv & (Z <= 22)
        rv = _ell(X, Y, Z, (16, 23, 14), (8, 6, 8)) & ~outer & (Z <= 21)
        rv &= ~ndi.binary_dilation(lv, ST26)
        gt[myo] = MYO; gt[lv] = LV; gt[rv] = RV
        return gt, 4, np.array([0.25, 0.8, 0.45, 0.78])
    if obj == "kidney":
        c = np.array([15.5, 15.5, 15.5])
        gt[_ell(X, Y, Z, c, (13, 9, 11))] = 1
        gt[_ell(X, Y, Z, c + (5, 1, 2), (4, 4, 4))] = 2
        gt[_ell(X, Y, Z, c + (-6, -1, -3), (3, 3, 3))] = 3
        return gt, 4, np.array([0.3, 0.6, 0.72, 0.12])
    if obj.startswith("shells"):
        K = int(obj[-1]); c = (n - 1) / 2
        for k in range(1, K):
            r = 14.0 - (k - 1) * (14.0 - 3.0) / max(K - 2, 1)
            sh = 0.3 * (k - 1)
            gt += _ell(X, Y, Z, (c + sh, c, c - sh), (r, 0.92 * r, 0.86 * r)).astype(np.int64)
        return gt, K, np.array([0.15, 0.7, 0.3, 0.75, 0.35, 0.8, 0.4])[:K]
    if obj.startswith("layers"):
        K = int(obj[-1]); th = 24.0 / (K - 1)
        for k in range(1, K):
            b = 4 + k * th + 2.0 * np.sin(2 * np.pi * Y / 32) * np.cos(2 * np.pi * Z / 40) \
                + 0.4 * np.sin(2 * np.pi * Z / 16 + k)
            gt += (X >= b).astype(np.int64)
        return gt, K, np.array([0.1, 0.6, 0.3, 0.7, 0.35, 0.8, 0.2, 0.65])[:K]
    raise ValueError(obj)


def phantom_field(gt, K, mu, noise, seed=0):
    """Интенсивность: размытая кусочно-постоянная плюс шум; P - произведение правдоподобия и сдвинутого
    размытого априорного распределения (аналог поля пространственной согласованности)."""
    rng = np.random.default_rng(seed)
    I = ndi.gaussian_filter(mu[gt], 0.6) + noise * rng.standard_normal(gt.shape)
    lik = np.exp(-(I[None] - mu[:, None, None, None]) ** 2 / (2 * noise ** 2))
    shifted = np.roll(gt, (2, 1, -1), axis=(0, 1, 2))
    prior = np.stack([ndi.gaussian_filter((shifted == k).astype(float), 2.5) for k in range(K)])
    prior = 0.85 * prior + 0.15 / K
    P = lik * prior
    P /= P.sum(0, keepdims=True)
    return I, P


def graph_for(obj, spacing, lam_con):
    if obj == "heart":
        return heart_graph(spacing, lam_con)
    if obj == "kidney":
        return kidney_graph(spacing)
    if obj.startswith("shells"):
        return shells_graph(int(obj[-1]), spacing)
    if obj.startswith("layers"):
        return layers_graph(int(obj[-1]), spacing)
    raise ValueError(obj)


# ------------------------------------------------------------------ восстановление допустимости (подраздел 4.1.2)

def _largest(m):
    lab, nl = ndi.label(m, ST26)
    if nl == 0:
        return m.copy()
    sz = ndi.sum(np.ones_like(lab), lab, range(1, nl + 1))
    return lab == (1 + int(np.argmax(sz)))


def _fill(m, slice_axis):
    m = ndi.binary_fill_holes(m)
    if slice_axis is not None:
        m = m.copy()
        for k in range(m.shape[slice_axis]):
            sl = [slice(None)] * 3; sl[slice_axis] = k
            m[tuple(sl)] = ndi.binary_fill_holes(m[tuple(sl)])
    return m


def _rel_structure(rel):
    st = np.zeros((3, 3, 3), bool); st[1, 1, 1] = True
    for o, s in enumerate(C.OFFS):
        if rel[o]:
            st[s[0] + 1, s[1] + 1, s[2] + 1] = True
    return st


def restore(cost, g):
    """Начальное приближение в L_A по стоимостям cost (K, ...): cost = D для (4.1), cost = D^ для (4.30).
    Максимум принадлежности заменён минимумом стоимости (при равенстве - наименьший номер класса).
    Возвращает разметку или None (отказ инициализации)."""
    K = cost.shape[0]
    am = cost.argmin(0)
    if g.kind == "potts2":
        return am.astype(np.int64)
    if g.kind == "heart":
        R = _fill(_largest(np.isin(am, (LV, MYO))), g.slice_axis)
        lv = _largest(R & (cost[LV] <= cost[MYO]))
        u = np.zeros(am.shape, np.int64)
        u[R] = MYO; u[lv] = LV
        rv = _largest((am == RV) & ~R)
        rv &= ~ndi.binary_dilation(lv, _rel_structure(g.rel))
        u[rv] = RV
        return u
    if g.kind == "shells":
        R = _fill(_largest(am >= 1), None)
        u = R.astype(np.int64)
        for k in range(2, K):
            er = ndi.binary_erosion(R, ST26, border_value=0)
            amr = (k - 1) + cost[k - 1:].argmin(0)
            Rk = _fill(_largest((amr >= k) & er), None)
            if Rk.sum() == 0:
                return None
            u += Rk
            R = Rk
        return u
    if g.kind == "kidney":
        R = _fill(_largest(am >= 1), None)
        er = ndi.binary_erosion(R, ST26, border_value=0)
        amr = 1 + cost[1:].argmin(0)
        T = _fill(_largest((amr == 2) & er), None)
        Cy = _fill(_largest((amr == 3) & er & ~ndi.binary_dilation(T, ST26)), None)
        u = R.astype(np.int64); u[T] = 2; u[Cy] = 3
        return u
    if g.kind == "layers":
        return _layers_dp(cost)
    raise ValueError(g.kind)


def _layers_dp(cost):
    """Монотонная по оси 0 последовательность меток 0, ..., K-1 без пропусков с наименьшей суммой стоимостей."""
    K, nx, ny, nz = cost.shape
    u = np.zeros((nx, ny, nz), np.int64)
    for y in range(ny):
        for z in range(nz):
            d = cost[:, :, y, z]
            cst = np.full((nx, K), np.inf); bp = np.zeros((nx, K), np.int64)
            cst[0, 0] = d[0, 0]
            for x in range(1, nx):
                stay = cst[x - 1]
                up = np.concatenate([[np.inf], cst[x - 1, :-1]])
                take_up = up < stay
                cst[x] = np.where(take_up, up, stay) + d[:, x]
                bp[x] = np.where(take_up, np.arange(K) - 1, np.arange(K))
            k = K - 1
            for x in range(nx - 1, -1, -1):
                u[x, y, z] = k; k = bp[x, k]
    return u
