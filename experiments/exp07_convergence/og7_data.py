"""Данные для эксперимента статьи 7: ACDC (МРТ, K = 4) и синтетические фантомы с K = 3…8."""
import glob
import math
import os

import numpy as np
from scipy import ndimage as ndi

import og7_graph as G


# ------------------------------------------------------------------ ACDC
def list_acdc(root):
    paths = sorted(glob.glob(os.path.join(root, "**", "*_gt.nii*"), recursive=True))
    out, seen = [], set()
    for p in paths:
        if "frame" not in os.path.basename(p).lower():
            continue
        stem = p[: p.rfind("_gt.nii")]
        img = next((stem + e for e in (".nii.gz", ".nii") if os.path.exists(stem + e)), None)
        cid = os.path.basename(stem)
        if img and cid not in seen:
            seen.add(cid)
            out.append({"dataset": "ACDC", "id": cid, "image": img, "label": p})
    return out


def _normalize(I):
    lo, hi = np.percentile(I, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((I - lo) / (hi - lo), 0.0, 1.0)


def load_acdc(case, margin=5):
    import nibabel as nib
    img = nib.load(case["image"])
    I = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float64)
    L = np.rint(np.asarray(nib.load(case["label"]).get_fdata(dtype=np.float32))).astype(np.int64)
    if I.ndim == 4:
        I = I[..., 0]
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    heart = L > 0
    if not heart.any():
        return None
    idx = np.argwhere(heart)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, L.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    return {"I": _normalize(I[box]), "ref": L[box], "spacing": spacing}


# ------------------------------------------------------------------ модели принадлежности
def hist_logf(I, ref, K, bins=64, alpha=1.0):
    """ln f_k(I) по гистограммам классов эталонной разметки (признак оператора (2.6), β = 1, b = 0)."""
    j = np.clip((I * bins).astype(int), 0, bins - 1)
    out = []
    for k in range(K):
        cnt = np.bincount(j[ref == k].ravel(), minlength=bins).astype(np.float64) + alpha
        out.append(np.log(cnt / cnt.sum() * bins))
    out = np.array(out)

    def apply(J):
        jj = np.clip((np.clip(J, 0, 1) * bins).astype(int), 0, bins - 1)
        return out[:, jj]
    return apply


def gauss_logf(means, tau):
    means = np.asarray(means, dtype=np.float64)

    def apply(J):
        return -((J[None] - means[:, None, None, None]) ** 2) / (2 * tau * tau)
    return apply


def softmax(logf):
    mx = logf.max(axis=0)
    e = np.exp(logf - mx)
    return e / e.sum(axis=0)


# ------------------------------------------------------------------ фантомы
SPACINGS = {"iso": (1.0, 1.0, 1.0), "tri": (0.7, 1.0, 2.5)}


def _grid(extent, sp):
    sp = np.asarray(sp, dtype=np.float64)
    shape = np.maximum(np.round(np.asarray(extent) / sp).astype(int), 3)
    ax = [(np.arange(n) + 0.5) * d for n, d in zip(shape, sp)]
    return np.meshgrid(*ax, indexing="ij"), shape


def _ell(X, Y, Z, c, r):
    return ((X - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2 + ((Z - c[2]) / r[2]) ** 2


def phantom(kind, K, spacing, seed, noise=0.08, blur_mm=1.0):
    """Возвращает I, эталон ref, spec, средние интенсивности классов."""
    rng = np.random.default_rng(7000 + 97 * seed + 13 * K + len(kind))
    if kind == "heart":
        (X, Y, Z), shape = _grid((68, 68, 56), spacing)
        c = np.array([34.0, 34.0, 28.0]) + rng.uniform(-2, 2, 3)
        r = np.array([12.0, 10.0, 17.0]) * rng.uniform(0.9, 1.1, 3)
        lvc = c + np.array([-6.0, 0.0, 0.0])
        lv = _ell(X, Y, Z, lvc, r) <= 1
        myo = (_ell(X, Y, Z, lvc, r + 6.0) <= 1) & ~lv
        rv = (_ell(X, Y, Z, c + np.array([16.0, 0, 0]), np.array([9.0, 15.0, 19.0])) <= 1) & ~lv & ~myo
        ref = np.zeros(shape, dtype=np.int64)
        ref[rv] = 1; ref[myo] = 2; ref[lv] = 3
        means = [0.15, 0.75, 0.35, 0.80]
        spec = G.spec_heart_phantom()
    elif kind == "chain":
        (X, Y, Z), shape = _grid((64, 64, 48), spacing)
        c = np.array([32.0, 32.0, 24.0]) + rng.uniform(-2, 2, 3)
        r0 = np.array([28.0, 26.0, 20.0]) * rng.uniform(0.95, 1.05, 3)
        ref = np.zeros(shape, dtype=np.int64)
        step = 0.8 * min(r0) / (K - 1)
        for k in range(1, K):
            rr = r0 - (k - 1) * step * np.array([1.0, 1.0, r0[2] / r0[0]])
            ref[_ell(X, Y, Z, c, rr) <= 1] = k
        means = [0.1 + 0.8 * k / (K - 1) for k in range(K)]
        spec = G.spec_chain(K)
    elif kind == "kidney":
        (X, Y, Z), shape = _grid((64, 64, 48), spacing)
        c = np.array([32.0, 32.0, 24.0]) + rng.uniform(-2, 2, 3)
        kid = _ell(X, Y, Z, c, np.array([24.0, 16.0, 18.0]) * rng.uniform(0.95, 1.05, 3)) <= 1
        tum = _ell(X, Y, Z, c + np.array([-9.0, 2.0, 0.0]), np.array([7.0, 7.0, 7.0])) <= 1
        cys = _ell(X, Y, Z, c + np.array([10.0, -2.0, 0.0]), np.array([6.0, 6.0, 6.0])) <= 1
        ref = np.zeros(shape, dtype=np.int64)
        ref[kid] = 1; ref[tum & kid] = 2; ref[cys & kid & ~tum] = 3
        means = [0.2, 0.55, 0.62, 0.9]
        spec = G.spec_kidney()
    elif kind == "layers":
        (X, Y, Z), shape = _grid((64, 64, 48), spacing)
        th = 40.0 / K
        ref = np.zeros(shape, dtype=np.int64)
        ph = rng.uniform(0, 2 * math.pi, 2)
        for k in range(1, K):
            zb = 4.0 + k * th + 1.5 * np.sin(2 * math.pi * X / 64 + ph[0]) * np.cos(2 * math.pi * Y / 64 + ph[1])
            ref[Z >= zb] = k
        means = [0.15 + 0.6 * (k % 2) + 0.1 * k / (K - 1) for k in range(K)]
        spec = G.spec_layers(K, axis=2)
    else:
        raise ValueError(kind)
    I = np.asarray(means)[ref]
    I = ndi.gaussian_filter(I, sigma=[blur_mm / d for d in spacing])
    I = I + rng.normal(0.0, noise, I.shape)
    return {"I": I, "ref": ref, "spacing": tuple(float(d) for d in spacing), "spec": spec,
            "means": means, "tau": noise}


def list_phantoms(seeds=(0, 1, 2)):
    out = []
    kinds = [("heart", 4), ("kidney", 4), ("chain", 3), ("chain", 5), ("chain", 7), ("layers", 4),
             ("layers", 6), ("layers", 8)]
    for kind, K in kinds:
        for spn in SPACINGS:
            for s in seeds:
                out.append({"dataset": "SYNTH", "id": f"{kind}{K}_{spn}_{s}", "kind": kind, "K": K,
                            "spacing": SPACINGS[spn], "seed": s})
    return out
