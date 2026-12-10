"""Данные эксперимента раздела 5.6 (гибридная модель): ACDC (источник) и M&Ms-1 (цель, по производителям).

Предобработка одинакова для всех исследований и не использует эталон:
  - пересчёт в плоскости среза к шагу 1,5 мм (билинейная интерполяция, разметка - ближайший сосед);
  - центральный кадр 160 x 160 вокселей (240 мм), при меньшем поле зрения - дополнение минимальным значением;
  - нормировка θ_н - процентили q_lo, q_hi интенсивности кадра (таблица 2.1), отсечение на [0, 1].
Классы: 0 - фон, 1 - ЛЖ, 2 - миокард ЛЖ, 3 - ПЖ.
"""
import math
import os

import numpy as np
from scipy import ndimage as ndi

import data10 as d10

LV, MYO, RV = 1, 2, 3
K = 4
SP = 1.5          # шаг в плоскости среза, мм
CROP = 160        # размер кадра в плоскости среза


def acdc_cases(root):
    return d10.list_acdc(root)


def mms_cases(root):
    return d10.expand(d10.list_mms(root)) if root and os.path.isdir(root) else []


def _crop_pad(X, fill):
    out = np.full((CROP, CROP) + X.shape[2:], fill, X.dtype)
    sx, sy = X.shape[0], X.shape[1]
    ax = max(0, (sx - CROP) // 2); bx = max(0, (CROP - sx) // 2)
    ay = max(0, (sy - CROP) // 2); by = max(0, (CROP - sy) // 2)
    nx, ny = min(sx, CROP), min(sy, CROP)
    out[bx:bx + nx, by:by + ny] = X[ax:ax + nx, ay:ay + ny]
    return out


def load(case):
    """Исходная интенсивность I (CROP, CROP, Z), эталон gt, шаги (SP, SP, dz)."""
    import nibabel as nib
    img = nib.load(case["image"])
    I = np.asarray(img.dataobj, dtype=np.float32)
    G = np.rint(np.asarray(nib.load(case["label"]).dataobj)).astype(np.int16)
    t = case.get("frame")
    if I.ndim == 4:
        if t is None:
            fr = d10._frames(G)
            if not fr:
                return None
            t = fr[0][0]
        I = I[..., t]
    if G.ndim == 4:
        G = G[..., t]
    zo = [float(z) for z in img.header.get_zooms()[:3]]
    L = np.zeros(G.shape, np.int16)
    for src, dst in case["map"].items():
        L[G == src] = dst
    if not ((L == LV).any() and (L == MYO).any() and (L == RV).any()):
        return None
    f = (zo[0] / SP, zo[1] / SP, 1.0)
    I = ndi.zoom(I, f, order=1)
    L = ndi.zoom(L, f, order=0)
    I = _crop_pad(I, float(I.min()))
    L = _crop_pad(L, 0)
    return {"I": I.astype(np.float32), "gt": L.astype(np.int64), "spacing": (SP, SP, zo[2]),
            "id": case["id"], "patient": case["patient"], "vendor": case["vendor"], "dataset": case["dataset"]}


def normalize(I, q_lo, q_hi):
    """θ_н = (q_lo, q_hi), проценты."""
    lo, hi = np.percentile(I, [q_lo, q_hi])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((I - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def noise_level(I):
    """σ̂_ш (5.10) по исходной интенсивности."""
    import calib10
    return calib10.noise_mad(I.astype(np.float64))


def volume_ml(u, k, spacing):
    return float((u == k).sum()) * spacing[0] * spacing[1] * spacing[2] / 1000.0


def split_patients(cases, frac_a, seed, tag):
    pats = sorted({c["patient"] for c in cases})
    rng = np.random.default_rng([seed, _h(tag)])
    pats = [pats[i] for i in rng.permutation(len(pats))]
    na = int(round(len(pats) * frac_a))
    A = set(pats[:na])
    return [c for c in cases if c["patient"] in A], [c for c in cases if c["patient"] not in A]


def _h(s):
    v = 0
    for ch in s.encode("utf-8"):
        v = (v * 131 + ch) % 2147483647
    return v
