"""Данные эксперимента раздела 5.6 (самокалибровка, разделы 5.1, 5.2): ACDC (источник) и M&Ms (цель).

Классы: 0 - фон, 1 - ЛЖ, 2 - миокард ЛЖ, 3 - ПЖ (как в og_exp8).
ACDC: 3 - ЛЖ, 2 - миокард ЛЖ, 1 - ПЖ; M&Ms-1 и M&Ms-2: 1 - ЛЖ, 2 - миокард ЛЖ, 3 - ПЖ.

Область интереса - параллелепипед эталонной разметки с отступом (как в og_exp7 - og_exp9). Это упрощение:
правило грубой локализации без эталона в эксперименте не проверяется и одинаково для всех вариантов сравнения.
"""
import csv
import glob
import math
import os
import re

import numpy as np

LV, MYO, RV = 1, 2, 3
K = 4


# ------------------------------------------------------------------ перечень исследований

def list_acdc(root):
    """Файлы patientXXX_frameYY.nii[.gz] и ..._gt.nii[.gz] в любых подпапках; одна запись на кадр (КД, КС)."""
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.join(root, "**", "*_gt.nii*"), recursive=True)):
        base = os.path.basename(p)
        if "frame" not in base.lower():
            continue
        stem = p[: p.rfind("_gt.nii")]
        img = next((stem + e for e in (".nii.gz", ".nii") if os.path.exists(stem + e)), None)
        cid = os.path.basename(stem)
        if img and cid not in seen:
            seen.add(cid)
            pid = cid.split("_")[0]
            out.append({"dataset": "ACDC", "id": cid, "patient": pid, "image": img, "label": p,
                        "frame": None, "vendor": "ACDC", "map": {3: LV, 2: MYO, 1: RV}})
    return out


def _read_vendor_table(root):
    """Таблица M&Ms с производителем: любой CSV в дереве, где есть столбец с 'vendor' в названии."""
    table = {}
    for path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                rd = csv.DictReader(f)
                cols = rd.fieldnames or []
                vcol = next((c for c in cols if "vendor" in c.lower() and "name" not in c.lower()), None)
                vname = next((c for c in cols if "vendorname" in c.replace(" ", "").lower()), None)
                icol = next((c for c in cols if c.lower().replace(" ", "") in
                             ("externalcode", "subject_code", "subjectcode", "code", "id")), None)
                if (vcol or vname) and icol:
                    for r in rd:
                        key = str(r[icol]).strip()
                        v = (r.get(vcol) or r.get(vname) or "").strip()
                        if key and v:
                            table[key] = v
        except Exception:
            continue
    return table


def list_mms(root):
    """M&Ms-1 (<код>_sa.nii.gz, <код>_sa_gt.nii.gz, 4D) и M&Ms-2 (<код>_SA_ED.nii.gz, <код>_SA_ED_gt.nii.gz).
    Длинноосевые серии (LA) не используются. Для 4D-разметки берутся кадры, где разметка не пуста (КД, КС)."""
    vend = _read_vendor_table(root)
    out = []
    for p in sorted(glob.glob(os.path.join(root, "**", "*_gt.nii*"), recursive=True)):
        base = os.path.basename(p)
        if re.search(r"_LA", base, re.I):
            continue
        if not re.search(r"_sa", base, re.I):
            continue
        stem = p[: p.rfind("_gt.nii")]
        img = next((stem + e for e in (".nii.gz", ".nii") if os.path.exists(stem + e)), None)
        if img is None:
            continue
        code = os.path.basename(stem).split("_")[0]
        v = vend.get(code, vend.get(code.lstrip("0"), "unknown"))
        v = ("M&Ms-2 " if re.search(r"_SA_E[DS]", base) else "M&Ms-1 ") + v
        out.append({"dataset": "MMS", "id": os.path.basename(stem), "patient": code, "image": img,
                    "label": p, "frame": "auto", "vendor": v, "map": {1: LV, 2: MYO, 3: RV}})
    return out


def describe(acdc_root, mms_root):
    a = list_acdc(acdc_root) if acdc_root and os.path.isdir(acdc_root) else []
    m = list_mms(mms_root) if mms_root and os.path.isdir(mms_root) else []
    vs = {}
    for c in m:
        vs[c["vendor"]] = vs.get(c["vendor"], 0) + 1
    return {"acdc_files": len(a), "acdc_patients": len({c["patient"] for c in a}),
            "mms_series": len(m), "mms_vendors": vs}


# ------------------------------------------------------------------ загрузка

def _bbox(mask, margin):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def _downsample(I, L, spacing, f):
    """Огрубление в плоскости среза (оси 0, 1) в f раз усреднением блоков (полуогрубление, ср. (4.38))."""
    if f == 1:
        return I, L, spacing
    sh = [(I.shape[0] // f) * f, (I.shape[1] // f) * f, I.shape[2]]
    I = I[:sh[0], :sh[1], :]
    new = (sh[0] // f, f, sh[1] // f, f, sh[2])
    I = I.reshape(new).mean(axis=(1, 3))
    if L is not None:
        L = L[:sh[0], :sh[1], :]
        oh = np.stack([(L == k).reshape(new).mean(axis=(1, 3)) for k in range(K)])
        L = oh.argmax(0)
    return I, L, (spacing[0] * f, spacing[1] * f, spacing[2])


def _frames(G):
    if G.ndim == 3:
        return [(None, G)]
    out = []
    for t in range(G.shape[3]):
        g = G[..., t]
        if (g > 0).any():
            out.append((t, g))
    return out


def expand(cases):
    """Для 4D-разметки M&Ms-1 - одна запись на размеченный кадр."""
    import nibabel as nib
    out = []
    for c in cases:
        if c["frame"] != "auto":
            out.append(c)
            continue
        G = np.asarray(nib.load(c["label"]).dataobj)
        if G.ndim == 3:
            d = dict(c); d["frame"] = None
            out.append(d)
            continue
        for t, _ in _frames(G):
            d = dict(c); d["frame"] = t; d["id"] = f"{c['id']}_t{t:02d}"
            out.append(d)
    return out


def load(case, max_vox=60_000, margin=5):
    """Объём, эталон, шаги. Интенсивность - исходная (без нормировки); нормировка - в model10.
    Уменьшение в плоскости среза до max_vox вокселей (целым множителем)."""
    import nibabel as nib
    img = nib.load(case["image"])
    I = np.asarray(img.dataobj, dtype=np.float64)
    G = np.rint(np.asarray(nib.load(case["label"]).dataobj)).astype(np.int64)
    t = case.get("frame")
    if I.ndim == 4:
        if t is None:
            fr = _frames(G)
            if not fr:
                return None
            t = fr[0][0]
        I = I[..., t]
    if G.ndim == 4:
        G = G[..., t]
    sp = tuple(float(z) for z in img.header.get_zooms()[:3])
    L = np.zeros_like(G)
    for src, dst in case["map"].items():
        L[G == src] = dst
    if not ((L == LV).any() and (L == MYO).any() and (L == RV).any()):
        return None
    box = _bbox(L > 0, margin)
    I, L = I[box], L[box]
    f = max(1, int(math.ceil(math.sqrt(I.size / max_vox)))) if max_vox else 1
    I, L, sp = _downsample(I, L, sp, f)
    return {"I": I, "gt": L.astype(np.int64), "spacing": sp, "factor": f, "id": case["id"],
            "vendor": case["vendor"], "dataset": case["dataset"], "patient": case["patient"]}


def coarse(V):
    """Грубый уровень глобального этапа (5.15): огрубление в плоскости среза в 2 раза."""
    I, L, sp = _downsample(V["I"], V["gt"], V["spacing"], 2)
    W = dict(V); W.update({"I": I, "gt": L.astype(np.int64), "spacing": sp})
    return W


def affine(V, a, b):
    W = dict(V); W["I"] = a * V["I"] + b
    return W
