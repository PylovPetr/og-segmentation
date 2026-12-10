"""Данные эксперимента 3.6 (статья 6): ACDC, M&Ms, синтетические эллипсоиды;
маска ЛЖ, область интереса, нормировка, площадь по граням (лемма 3.10),
расстояние со знаком до поверхности."""
import csv
import glob
import math
import os
import re

import numpy as np
from scipy import ndimage as ndi

try:
    import nibabel as nib
except ImportError:  # pragma: no cover
    nib = None


# ---------------------------------------------------------------- геометрия маски

def face_area(M, sp):
    """F_k – сумма площадей граней между 6-соседними вокселями, ровно один из которых в M (лемма 3.10)."""
    P = np.pad(M.astype(bool), 1)
    F = 0.0
    for ax in range(3):
        n = int(np.count_nonzero(np.diff(P, axis=ax)))
        other = [sp[a] for a in range(3) if a != ax]
        F += n * other[0] * other[1]
    return F


def area_est(M, sp):
    """Оценка площади поверхности A_k = 2/3 F_k (подраздел 3.4.4)."""
    return 2.0 / 3.0 * face_area(M, sp)


def sdf(M, sp):
    """Расстояние со знаком (мм, положительное снаружи) от центра вокселя до границы маски.
    Поправка на половину шага в плоскости среза: rho = 0 на границе между соседними вокселями
    в плоскости; в направлении межсрезового шага ошибка дискретизации остаётся (см. README)."""
    M = M.astype(bool)
    half = 0.25 * (sp[0] + sp[1])
    d_out = ndi.distance_transform_edt(~M, sampling=sp)
    d_in = ndi.distance_transform_edt(M, sampling=sp)
    return np.where(M, -(d_in - half), d_out - half)


def surface_voxels(M):
    """Граничные воксели маски (6-связная эрозия)."""
    M = M.astype(bool)
    er = ndi.binary_erosion(M, structure=ndi.generate_binary_structure(3, 1), border_value=0)
    return M & ~er


def nearest_surface_index(M, sp):
    B = surface_voxels(M)
    _, ind = ndi.distance_transform_edt(~B, sampling=sp, return_indices=True)
    return ind  # (3,)+shape


def bbox(mask, margin):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - np.asarray(margin), 0)
    hi = np.minimum(idx.max(0) + np.asarray(margin) + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def normalize(I, roi=None):
    v = I[roi] if roi is not None else I
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((I - lo) / (hi - lo), 0.0, 1.0)


def resample_iso(rho, sp, step=1.0):
    """Линейная интерполяция поля rho на изотропную решётку с шагом step (мм)."""
    shape = rho.shape
    ext = [(n - 1) * s for n, s in zip(shape, sp)]
    new = [int(math.floor(e / step)) + 1 for e in ext]
    grids = np.meshgrid(*[np.arange(n) * step / s for n, s in zip(new, sp)], indexing='ij')
    out = ndi.map_coordinates(rho, grids, order=1, mode='nearest')
    return out, (step, step, step)


# ---------------------------------------------------------------- эллипсоиды (лемма 3.10)

def ellipsoid_area(a, b, c):
    """Площадь поверхности эллипсоида (формула Лежандра)."""
    from scipy.special import ellipeinc, ellipkinc
    a, b, c = sorted((a, b, c), reverse=True)
    if abs(a - c) < 1e-12:
        return 4.0 * math.pi * a * a
    phi = math.acos(c / a)
    m = (a * a * (b * b - c * c)) / (b * b * (a * a - c * c))
    s = math.sin(phi)
    return 2 * math.pi * c * c + 2 * math.pi * a * b / s * (ellipeinc(phi, m) * s * s + ellipkinc(phi, m) * math.cos(phi) ** 2)


def random_rotation(rng):
    q = rng.standard_normal(4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def ellipsoid_mask(axes, sp, R, rng):
    r = max(axes) + 3 * max(sp)
    n = [int(math.ceil(2 * r / s)) + 1 for s in sp]
    off = rng.uniform(-0.5, 0.5, 3) * np.asarray(sp)  # случайное положение относительно решётки
    g = np.meshgrid(*[(np.arange(k) - (k - 1) / 2) * s for k, s in zip(n, sp)], indexing='ij')
    X = np.stack([gi.ravel() for gi in g]) - off[:, None]
    Y = R.T @ X
    q = (Y[0] / axes[0]) ** 2 + (Y[1] / axes[1]) ** 2 + (Y[2] / axes[2]) ** 2
    return (q <= 1.0).reshape(n)


# ---------------------------------------------------------------- ACDC

def _info(pdir):
    d = {}
    p = os.path.join(pdir, 'Info.cfg')
    if os.path.exists(p):
        for line in open(p, encoding='utf-8', errors='ignore'):
            if ':' in line:
                k, v = line.split(':', 1); d[k.strip()] = v.strip()
    return d


def list_acdc(root):
    """Пациенты ACDC в любых подпапках root; 001–100 – обучающая часть, 101–150 – тестовая."""
    out = []
    for cfg in sorted(glob.glob(os.path.join(root, '**', 'Info.cfg'), recursive=True)):
        pdir = os.path.dirname(cfg); pid = os.path.basename(pdir)
        m = re.match(r'patient(\d+)$', pid)
        if not m:
            continue
        info = _info(pdir)
        try:
            ed, es = int(info['ED']), int(info['ES'])
        except (KeyError, ValueError):
            continue
        f = lambda fr, gt: os.path.join(pdir, f'{pid}_frame{fr:02d}{"_gt" if gt else ""}.nii.gz')
        if not all(os.path.exists(f(fr, g)) for fr in (ed, es) for g in (0, 1)):
            continue
        num = int(m.group(1))
        out.append({'dataset': 'ACDC', 'id': pid, 'split': 'train' if num <= 100 else 'test',
                    'group': info.get('Group', ''), 'vendor': 'Siemens',
                    'files': {'ED': (f(ed, 0), f(ed, 1)), 'ES': (f(es, 0), f(es, 1))}})
    return out


ACDC_LV, ACDC_MYO = 3, 2
MMS_LV, MMS_MYO = 1, 2


def load_acdc(case):
    out = {}
    for ph, (fi, fg) in case['files'].items():
        img = nib.load(fi)
        out[ph] = (img.get_fdata(dtype=np.float32), np.rint(nib.load(fg).get_fdata()).astype(np.int16))
        sp = tuple(float(x) for x in img.header.get_zooms()[:3])
    return out, sp, ACDC_LV, ACDC_MYO


# ---------------------------------------------------------------- M&Ms

def _read_mms_csv(root):
    info = {}
    for p in glob.glob(os.path.join(root, '**', '*.csv'), recursive=True):
        try:
            with open(p, encoding='utf-8-sig', errors='ignore') as fh:
                rows = list(csv.DictReader(fh))
        except Exception:
            continue
        if not rows:
            continue
        keys = {k.lower().strip(): k for k in rows[0].keys() if k}
        kc = next((keys[k] for k in keys if 'code' in k), None)
        if kc is None:
            continue
        kv = next((keys[k] for k in keys if k == 'vendorname'), None) or next((keys[k] for k in keys if 'vendor' in k), None)
        kce = next((keys[k] for k in keys if 'centre' in k or 'center' in k), None)
        for r in rows:
            info[r[kc].strip()] = {'vendor': (r.get(kv) or '').strip() if kv else '',
                                   'centre': (r.get(kce) or '').strip() if kce else ''}
    return info


def list_mms(root):
    """Размеченные исследования M&Ms: файлы <code>_sa.nii.gz и <code>_sa_gt.nii.gz в любых подпапках."""
    info = _read_mms_csv(root)
    out = []
    for g in sorted(glob.glob(os.path.join(root, '**', '*_sa_gt.nii*'), recursive=True)):
        img = g.replace('_sa_gt.nii', '_sa.nii')
        if not os.path.exists(img):
            continue
        code = os.path.basename(g).split('_sa_gt')[0]
        part = 'Training' if 'train' in g.lower() else ('Validation' if 'valid' in g.lower() else 'Testing')
        meta = info.get(code, {})
        out.append({'dataset': 'M&Ms', 'id': code, 'split': 'external', 'part': part,
                    'vendor': meta.get('vendor', ''), 'centre': meta.get('centre', ''),
                    'files': {'4D': (img, g)}})
    return out


def load_mms(case):
    fi, fg = case['files']['4D']
    img = nib.load(fi)
    I4 = img.get_fdata(dtype=np.float32); G4 = np.rint(nib.load(fg).get_fdata()).astype(np.int16)
    sp = tuple(float(x) for x in img.header.get_zooms()[:3])
    frames = [t for t in range(G4.shape[3]) if np.any(G4[..., t] == MMS_LV)]
    if len(frames) < 2:
        raise ValueError('в эталоне меньше двух размеченных фаз')
    vols = {t: int((G4[..., t] == MMS_LV).sum()) for t in frames}
    ed = max(frames, key=lambda t: vols[t]); es = min(frames, key=lambda t: vols[t])
    out = {'ED': (I4[..., ed], G4[..., ed]), 'ES': (I4[..., es], G4[..., es])}
    return out, sp, MMS_LV, MMS_MYO


def load_case(case):
    return load_acdc(case) if case['dataset'] == 'ACDC' else load_mms(case)


def check_lv_label(gt, lv, myo):
    """Проверка, что метка lv – полость ЛЖ: доля соседей-миокарда на её границе больше, чем у другой полости."""
    others = [l for l in np.unique(gt) if l not in (0, myo)]
    def frac(l):
        B = surface_voxels(gt == l)
        D = ndi.binary_dilation(B) & ~(gt == l)
        return float(np.mean(gt[D] == myo)) if D.any() else 0.0
    f = {int(l): frac(l) for l in others}
    return max(f, key=f.get) == lv if f else True, f
