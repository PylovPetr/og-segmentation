"""Данные, поля принадлежности, графы отношений и начальное приближение к статье 9.

MM-WHS (КТ, K = 8): 0 - фон, 1 - ЛЖ, 2 - ПЖ, 3 - ЛП, 4 - ПП, 5 - миокард ЛЖ, 6 - восходящая аорта,
7 - лёгочная артерия (порядок таблицы 2.2). Коды разметки MM-WHS: 500, 600, 420 (и 421), 550, 205, 820, 850.
KiTS21 (КТ, K = 4): 0 - фон, 1 - почка, 2 - опухоль, 3 - киста; область интереса - для каждой почки (Р27).
Фантомы: сердце (K = 4) и почка (K = 4) из og_exp8 с масштабированием на размер n.
"""
import glob
import math
import os

import numpy as np
from scipy import ndimage as ndi

import og9_core as C

ST26 = np.ones((3, 3, 3), bool)

# MM-WHS
LV, RV, LA, RA, MYO, AO, PA = 1, 2, 3, 4, 5, 6, 7
MMWHS_CODES = {500: LV, 600: RV, 420: LA, 421: LA, 550: RA, 205: MYO, 820: AO, 850: PA}
# фантом сердца K = 4 (как в og_exp8)
H4_LV, H4_MYO, H4_RV = 1, 2, 3


# ------------------------------------------------------------------ перечни исследований

def list_mmwhs(root):
    out = []
    for img in sorted(glob.glob(os.path.join(root, "**", "*_image.nii*"), recursive=True)):
        lab = img.replace("_image.nii", "_label.nii")
        if os.path.exists(lab):
            cid = os.path.basename(img).split("_image")[0]
            out.append({"dataset": "MMWHS", "id": cid, "image": img, "label": lab})
    return out


def list_kits(root):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "case_*"))):
        img = os.path.join(d, "imaging.nii.gz")
        lab = os.path.join(d, "aggregated_MAJ_seg.nii.gz")
        if os.path.exists(img) and os.path.exists(lab) and os.path.getsize(img) > 1_000_000:
            out.append({"dataset": "KITS", "id": os.path.basename(d), "image": img, "label": lab})
    return out


# ------------------------------------------------------------------ общие операции

def _bbox(mask, margin):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def factors_for(shape, spacing, max_vox):
    """Целые коэффициенты уменьшения по осям: увеличивается коэффициент оси с наименьшим текущим шагом,
    пока число вокселей больше max_vox."""
    f = [1, 1, 1]
    sh = list(shape)
    if max_vox is None or max_vox <= 0:
        return f
    while int(np.prod([sh[m] // f[m] for m in range(3)])) > max_vox:
        m = int(np.argmin([spacing[a] * f[a] if sh[a] // (f[a] + 1) >= 8 else np.inf for a in range(3)]))
        if not np.isfinite(spacing[m] * f[m]) or sh[m] // (f[m] + 1) < 8:
            break
        f[m] += 1
    return f


def downsample(I, L, spacing, f, K):
    """Усреднение интенсивности по блокам f; метка блока - наиболее частая."""
    if f == [1, 1, 1]:
        return I, L, tuple(spacing)
    sh = [(I.shape[m] // f[m]) * f[m] for m in range(3)]
    I = I[:sh[0], :sh[1], :sh[2]]
    L = L[:sh[0], :sh[1], :sh[2]]
    new = (sh[0] // f[0], f[0], sh[1] // f[1], f[1], sh[2] // f[2], f[2])
    I = I.reshape(new).mean(axis=(1, 3, 5))
    oh = np.stack([(L == k).reshape(new).mean(axis=(1, 3, 5)) for k in range(K)])
    return I, oh.argmax(0).astype(np.int64), tuple(spacing[m] * f[m] for m in range(3))


def window(I, lo, hi):
    return np.clip((I - lo) / (hi - lo), 0.0, 1.0)


# ------------------------------------------------------------------ загрузка

def load_mmwhs(case, max_vox, margin=5):
    import nibabel as nib
    img = nib.load(case["image"])
    G = np.rint(np.asarray(nib.load(case["label"]).dataobj)).astype(np.int16)
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    L = np.zeros(G.shape, np.int8)
    for code, k in MMWHS_CODES.items():
        L[G == code] = k
    unknown = int(((G > 0) & (L == 0)).sum())
    del G
    if not all((L == k).any() for k in range(1, 8)):
        return None
    box = _bbox(L > 0, margin)
    I = np.asarray(img.dataobj[box], dtype=np.float64)
    L = L[box].astype(np.int64)
    f = factors_for(I.shape, spacing, max_vox)
    I, L, sp = downsample(I, L, spacing, f, 8)
    return {"I": window(I, -200.0, 800.0), "gt": L, "spacing": sp, "factor": f, "unknown_codes": unknown,
            "native_spacing": spacing}


def load_kits_kidneys(case, max_vox, margin=5, min_frac=0.1, sub=None):
    """Список областей интереса - по одной на почку (компоненты разметки > 0); sub - номер почки (0, 1) или все."""
    import nibabel as nib
    img = nib.load(case["image"])
    G = np.rint(np.asarray(nib.load(case["label"]).dataobj)).astype(np.int8)
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    G[(G < 0) | (G > 3)] = 0
    lab, nl = ndi.label(G > 0, ST26)
    if nl == 0:
        return []
    sz = ndi.sum(np.ones_like(lab), lab, range(1, nl + 1))
    order = np.argsort(-sz)
    out = []
    for r, ci in enumerate(order[:2]):
        if sz[ci] < min_frac * sz[order[0]] or (sub is not None and r != sub):
            continue
        box = _bbox(lab == ci + 1, margin)
        Ii = np.asarray(img.dataobj[box], dtype=np.float64)
        Li = G[box].astype(np.int64)
        f = factors_for(Ii.shape, spacing, max_vox)
        Ii, Li, sp = downsample(Ii, Li, spacing, f, 4)
        out.append({"I": window(Ii, -200.0, 400.0), "gt": Li, "spacing": sp, "factor": f,
                    "sub": f"k{r + 1}", "native_spacing": spacing})
    return out


# ------------------------------------------------------------------ поле принадлежности

def hist_field(I, gt, K, bins=64, alpha=1.0):
    """P по (2.6) с признаком ln f_k (гистограммы интенсивности классов эталонной разметки), как в og_exp7, og_exp8:
    проверка свойств метода, а не качества сегментации."""
    idx = np.clip((I * bins).astype(int), 0, bins - 1)
    logf = np.empty((K,) + I.shape)
    for k in range(K):
        cnt = np.bincount(idx[gt == k].ravel(), minlength=bins).astype(np.float64) + alpha
        logf[k] = np.log(cnt / cnt.sum() * bins)[idx]
    mx = logf.max(0)
    P = np.exp(logf - mx)
    P /= P.sum(0, keepdims=True)
    return P


def sigma_I_estimate(I):
    tot, cnt = 0.0, 0
    for ax in range(3):
        d = np.diff(I, axis=ax)
        tot += float((d * d).sum()); cnt += d.size
    return math.sqrt(tot / max(cnt, 1)) or 1.0


# ------------------------------------------------------------------ графы

def rel_offsets(spacing):
    """S_отн (Р63): при шаге между срезами не меньше удвоенного наименьшего шага - смещения в плоскости среза."""
    sp = np.asarray(spacing, float)
    a = int(np.argmax(sp))
    others = np.delete(sp, a)
    if sp[a] >= 2.0 * others.min():
        return np.array([s[a] == 0 for s in C.OFFS]), a
    return np.ones(26, bool), None


def heart8_graph(spacing, lam_con=1.0):
    """MM-WHS, K = 8: миокард ЛЖ ⊃ ЛЖ с выходами {ЛП, аорта} - запрещённые пары ЛЖ с {фон, ПЖ, ПП, ЛА} (жёсткое);
    обязательная смежность миокарда ЛЖ с ЛЖ и ПЖ (жёсткая); связность всех структур - мягкая (lam_con, w_k = 1).
    Мягкие смежности ЛЖ - ЛП, ПЖ - ПП (таблица 2.[N]) не включены."""
    K = 8
    rel, sa = rel_offsets(spacing)
    A = np.ones((K, K)); np.fill_diagonal(A, 0)
    F = np.zeros((K, K), bool)
    for c in (0, RV, RA, PA):
        F[LV, c] = F[c, LV] = True
    return C.Graph(K, A, F, rel, adj_pairs=[(MYO, LV), (MYO, RV)], wcon=[0, 1, 1, 1, 1, 1, 1, 1],
                   lam_con=lam_con, kind="heart8", slice_axis=sa)


def heart4_graph(spacing, lam_con=1.0):
    """Фантом сердца K = 4 (конфигурация статей 7, 8)."""
    K = 4
    rel, sa = rel_offsets(spacing)
    A = np.ones((K, K)); np.fill_diagonal(A, 0)
    F = np.zeros((K, K), bool); F[H4_LV, H4_RV] = F[H4_RV, H4_LV] = True
    return C.Graph(K, A, F, rel, adj_pairs=[(H4_MYO, H4_LV), (H4_MYO, H4_RV)], wcon=[0, 1, 1, 1],
                   lam_con=lam_con, kind="heart4", slice_axis=sa)


def kidney_graph(spacing):
    """K = 4: почка ⊃ опухоль, почка ⊃ киста (запрещённые пары с фоном), опухоль рз киста - жёсткие
    (вычислительная конфигурация; жёсткость по Д2.4 не определена); накопленная область почки сохраняет топологию
    (одна компонента без полостей)."""
    K = 4
    rel, sa = rel_offsets(spacing)
    A = np.ones((K, K)); np.fill_diagonal(A, 0)
    F = np.zeros((K, K), bool)
    for a, b in [(2, 0), (3, 0), (2, 3)]:
        F[a, b] = F[b, a] = True
    topo = np.zeros((1, K), bool); topo[0, 1:] = True
    return C.Graph(K, A, F, rel, topo=topo, kind="kidney", slice_axis=sa)


# ------------------------------------------------------------------ фантомы

def phantom(obj, n):
    s = n / 32.0
    X, Y, Z = np.meshgrid(*[np.arange(n, dtype=float) / s] * 3, indexing="ij")

    def ell(c, r):
        return ((X - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2 + ((Z - c[2]) / r[2]) ** 2 <= 1.0

    gt = np.zeros((n,) * 3, np.int64)
    if obj == "heart":
        lv = ell((16, 13, 16), (6.5, 5.5, 9)) & (Z <= 24)
        outer = ell((16, 13, 16), (9.5, 8.5, 12))
        myo = outer & ~lv & (Z <= 22)
        rv = ell((16, 23, 14), (8, 6, 8)) & ~outer & (Z <= 21)
        rv &= ~ndi.binary_dilation(lv, ST26, iterations=max(1, int(round(s))))
        gt[myo] = H4_MYO; gt[lv] = H4_LV; gt[rv] = H4_RV
        return gt, 4, np.array([0.25, 0.8, 0.45, 0.78])
    if obj == "kidney":
        c = np.array([15.5, 15.5, 15.5])
        gt[ell(c, (13, 9, 11))] = 1
        gt[ell(c + (5, 1, 2), (4, 4, 4))] = 2
        gt[ell(c + (-6, -1, -3), (3, 3, 3))] = 3
        return gt, 4, np.array([0.3, 0.6, 0.72, 0.12])
    raise ValueError(obj)


def phantom_field(gt, K, mu, noise, seed=0):
    rng = np.random.default_rng(seed)
    s = gt.shape[0] / 32.0
    I = ndi.gaussian_filter(mu[gt].astype(float), 0.6 * s) + noise * rng.standard_normal(gt.shape)
    lik = np.exp(-(I[None] - mu[:, None, None, None]) ** 2 / (2 * noise ** 2))
    sh = tuple(int(round(v * s)) for v in (2, 1, -1))
    shifted = np.roll(gt, sh, axis=(0, 1, 2))
    prior = np.stack([ndi.gaussian_filter((shifted == k).astype(float), 2.5 * s) for k in range(K)])
    prior = 0.85 * prior + 0.15 / K
    P = lik * prior
    P /= P.sum(0, keepdims=True)
    return np.clip(I, 0, 1), P


def graph_for(kind, spacing, lam_con):
    if kind == "heart8":
        return heart8_graph(spacing, lam_con)
    if kind == "heart4":
        return heart4_graph(spacing, lam_con)
    if kind == "kidney":
        return kidney_graph(spacing)
    raise ValueError(kind)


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


def rel_structure(rel):
    st = np.zeros((3, 3, 3), bool); st[1, 1, 1] = True
    for o, s in enumerate(C.OFFS):
        if rel[o]:
            st[s[0] + 1, s[1] + 1, s[2] + 1] = True
    return st


def restore(cost, g):
    """Начальное приближение в L_A по стоимостям cost (K, ...) (минимум стоимости вместо максимума принадлежности).
    Иерархическое построение для древовидных графов; при неудаче класс L_A не гарантируется - проверяется отдельно."""
    am = cost.argmin(0)
    if g.kind in ("heart8", "heart4"):
        lvk, myk = (LV, MYO) if g.kind == "heart8" else (H4_LV, H4_MYO)
        R = _fill(_largest(np.isin(am, (lvk, myk))), g.slice_axis)
        inner = ndi.binary_erosion(R, rel_structure(g.rel), border_value=0)
        lv = _largest(inner & (cost[lvk] <= cost[myk]))
        u = np.zeros(am.shape, np.int64)
        u[R] = myk; u[lv] = lvk
        others = (RV, LA, RA, AO, PA) if g.kind == "heart8" else (H4_RV,)
        for c in others:
            m = _largest((am == c) & (u == 0))
            if g.F[lvk, c]:
                m &= ~ndi.binary_dilation(lv, rel_structure(g.rel))
                m = _largest(m)
            u[m & (u == 0)] = c
        return u
    if g.kind == "kidney":
        R = _fill(_largest(am >= 1), None)
        er = ndi.binary_erosion(R, ST26, border_value=0)
        amr = 1 + cost[1:].argmin(0)
        T = _largest((amr == 2) & er)
        Cy = _largest((amr == 3) & er & ~ndi.binary_dilation(T, ST26))
        u = R.astype(np.int64); u[T] = 2; u[Cy] = 3
        return u
    raise ValueError(g.kind)
