"""Эксперименты статьи 6 и раздела 3.6 (гипотезы Г3.6.3а, Г3.6.3б).

Э1 – лемма 3.10: F_k / A_k на эллипсоидах с известной площадью.
Э2 – моделирование методом Монте-Карло на эталонных масках ЛЖ ACDC (фазы КД, КС):
     согласие (3.33)–(3.36) с моделью смещения границы (3.28), занижение моделью независимых
     вокселей (3.27) (теорема 3.4), смещение ФВ при равномерном сдвиге (3.37), (3.38).
Э3 – фактические ошибки автоматической разметки ЛЖ (точный минимум (2.43) при K = 2):
     параметры по обучающей части ACDC, оценка sigma_c, sigma_u, L_кор по (3.41),
     проверка (3.33)–(3.35), (3.27), (3.32) и интервалов (3.40) на тестовой части ACDC и M&Ms.
Номера формул – по тексту докторской диссертации."""
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from scipy import optimize, stats

import og_core as oc
import data6 as dd

PHASES = ('ED', 'ES')


# ================================================================ аналитические формулы

def analytic_boundary(AD, AS, KDO, KSO, sc2, su2, Acor):
    """(3.33)–(3.35); дисперсии в мл^2 (объёмы в мм^3 -> делятся снаружи), ФВ – в долях."""
    sD2 = AD * AD * sc2 + AD * Acor * su2
    sS2 = AS * AS * sc2 + AS * Acor * su2
    cov = AD * AS * sc2
    return _propagate(sD2, sS2, cov, KDO, KSO)


def _propagate(sD2, sS2, cov, KDO, KSO):
    sD, sS = math.sqrt(max(sD2, 0)), math.sqrt(max(sS2, 0))
    r = cov / (sD * sS) if sD * sS > 0 else 0.0
    sSV = math.sqrt(max(sD2 + sS2 - 2 * cov, 0))
    q = KSO / KDO
    sEF = math.sqrt(max(q * q * sD2 - 2 * q * cov + sS2, 0)) / KDO
    return {'sD': sD, 'sS': sS, 'r': r, 'sSV': sSV, 'sEF': sEF}


def ef(KDO, KSO):
    return (KDO - KSO) / KDO


def field_norm(sig_vox):
    """Множитель нормировки сглаженного белого шума до единичной дисперсии."""
    n = [2 * int(math.ceil(4 * max(s, 0.3))) + 1 for s in sig_vox]
    d = np.zeros(n); d[tuple(k // 2 for k in n)] = 1.0
    r = ndi.gaussian_filter(d, sig_vox, mode='constant')
    return 1.0 / math.sqrt(float((r * r).sum()))


# ================================================================ Э1

def run_e1(rng_seed=6, n_rot=20):
    axes_list = [(25, 25, 25), (30, 22, 18), (40, 25, 15)]
    spacings = [(1.0, 1.0, 1.0), (1.0, 1.0, 2.5), (1.5, 1.5, 8.0)]
    rng = np.random.default_rng(rng_seed)
    rows = []
    for ax in axes_list:
        A = dd.ellipsoid_area(*ax)
        for sp in spacings:
            for k in range(n_rot + 1):
                R = np.eye(3) if k == 0 else dd.random_rotation(rng)
                M = dd.ellipsoid_mask(ax, sp, R, rng)
                F = dd.face_area(M, sp)
                rows.append({'axes': 'x'.join(str(a) for a in ax), 'spacing': 'x'.join(f'{s:g}' for s in sp),
                             'orient': 'axes' if k == 0 else 'random', 'A_true': A, 'F': F,
                             'F_over_A': F / A, 'A_est_rel_err': (2 * F / 3 - A) / A})
    return rows


# ================================================================ Э2

def _lv_masks(case):
    data, sp, lv, myo = dd.load_case(case)
    return {ph: data[ph][1] == lv for ph in PHASES}, sp


def _prep_phase(M, sp, iso, margin_mm=15.0):
    m = [int(math.ceil(margin_mm / s)) for s in sp]
    sl = dd.bbox(M, m)
    M = np.pad(M[sl], [(k, k) for k in m])
    rho = dd.sdf(M, sp)
    if iso:
        rho, sp = dd.resample_iso(rho, sp, 1.0)
        M = rho < 0
    dV = sp[0] * sp[1] * sp[2]
    return {'M': M, 'rho': rho, 'sp': sp, 'dV': dV, 'V': dV * M.sum(),
            'A': dd.area_est(M, sp), 'ind': dd.nearest_surface_index(M, sp)}


def e2_case(args):
    case, opt = args
    try:
        masks, sp0 = _lv_masks(case)
        P = {ph: _prep_phase(masks[ph], sp0, opt['iso']) for ph in PHASES}
    except Exception as e:  # noqa
        return {'error': f"{case['id']}: {e}"}
    grid_sb, grid_th, grid_L, n_mc = opt['sigma_b'], opt['theta'], opt['L'], opt['n_mc']
    smax = max(grid_sb)
    band = {}
    for ph in PHASES:
        p = P[ph]; b = np.abs(p['rho']) < 6 * smax + 2 * max(p['sp'])
        band[ph] = {'b': b, 'rho': p['rho'][b], 'inM': p['M'][b],
                    'flat': np.ravel_multi_index(tuple(ix[b] for ix in p['ind']), p['M'].shape)}
    rng = np.random.default_rng(opt['seed'] + int(''.join(c for c in case['id'] if c.isdigit()) or 0))
    norms = {(ph, L): (field_norm([L / math.sqrt(2) / s for s in P[ph]['sp']])) for ph in PHASES for L in grid_L}
    KDO, KSO = P['ED']['V'], P['ES']['V']
    configs = [(sb, th, L) for sb in grid_sb for th in grid_th for L in (grid_L if th < 1 else [grid_L[0]])]
    store = {c: {'eD': [], 'eS': [], 'R': [], 'Rb': []} for c in configs}
    for _ in range(n_mc):
        zc = rng.standard_normal()
        vals = {}
        for ph in PHASES:
            shape = P[ph]['M'].shape
            for L in grid_L:
                sig = [L / math.sqrt(2) / s for s in P[ph]['sp']]
                f = ndi.gaussian_filter(rng.standard_normal(shape), sig, mode='wrap') * norms[(ph, L)]
                vals[(ph, L)] = f.ravel()[band[ph]['flat']]
        for c in configs:
            sb, th, L = c
            sc, su = math.sqrt(th) * sb, math.sqrt(1 - th) * sb
            e = {}
            for ph in PHASES:
                bd = band[ph]
                thr = sc * zc + (su * vals[(ph, L)] if su > 0 else 0.0)
                new = bd['rho'] < thr
                e[ph] = P[ph]['dV'] * (int(np.count_nonzero(new & ~bd['inM'])) - int(np.count_nonzero(~new & bd['inM'])))
            st = store[c]; st['eD'].append(e['ED']); st['eS'].append(e['ES'])
            x, y, q = e['ED'] / KDO, e['ES'] / KDO, KSO / KDO
            exact = ef(KDO + e['ED'], KSO + e['ES']) - ef(KDO, KSO)
            lin = (KSO / KDO ** 2) * e['ED'] - e['ES'] / KDO
            st['R'].append(exact - lin)
            st['Rb'].append(abs(x) * (q * abs(x) + abs(y)) / (1 - abs(x)) if abs(x) < 1 else np.inf)  # (3.36)
    rows = []
    for c in configs:
        sb, th, L = c
        st = store[c]
        eD, eS = np.asarray(st['eD']), np.asarray(st['eS'])
        eSV = eD - eS
        eEF = ef(KDO + eD, KSO + eS) - ef(KDO, KSO)
        Acor = 2 * math.pi * L * L
        an = analytic_boundary(P['ED']['A'], P['ES']['A'], KDO, KSO, th * sb * sb, (1 - th) * sb * sb, Acor)
        ind = {}
        for ph in PHASES:
            p = P[ph]; pr = stats.norm.cdf(-p['rho'] / sb)
            ind[ph] = p['dV'] ** 2 * float((pr * (1 - pr)).sum())
        ai = _propagate(ind['ED'], ind['ES'], 0.0, KDO, KSO)
        R, Rb = np.abs(st['R']), np.asarray(st['Rb'])
        row = {'dataset': case['dataset'], 'id': case['id'], 'grid': 'iso1' if opt['iso'] else 'native',
               'sigma_b': sb, 'theta_c': th, 'L_kor': L, 'n_mc': n_mc,
               'KDO_ml': KDO / 1e3, 'KSO_ml': KSO / 1e3, 'A_ED_mm2': P['ED']['A'], 'A_ES_mm2': P['ES']['A'],
               'r_emp': float(np.corrcoef(eD, eS)[0, 1]) if eD.std() > 0 and eS.std() > 0 else np.nan,
               'r_an': an['r'], 'R_within_bound': float(np.mean(R <= Rb + 1e-12)),
               'R_med_rel': float(np.median(R / np.maximum(np.abs(eEF - np.asarray(st['R'])), 1e-12)))}
        for nm, emp, a1, a2 in (('KDO', eD, an['sD'], ai['sD']), ('KSO', eS, an['sS'], ai['sS']),
                                ('UO', eSV, an['sSV'], ai['sSV']), ('FV', eEF, an['sEF'], ai['sEF'])):
            sd = float(np.std(emp, ddof=1))
            row[f'sd_emp_{nm}'] = sd; row[f'sd_bnd_{nm}'] = a1; row[f'sd_ind_{nm}'] = a2
            row[f'ratio_bnd_{nm}'] = sd / a1 if a1 > 0 else np.nan
            row[f'ratio_ind_{nm}'] = sd / a2 if a2 > 0 else np.nan
        rows.append(row)
    # равномерный сдвиг (3.37), (3.38)
    shift_rows = []
    FV = ef(KDO, KSO); cconst = P['ED']['A'] / KDO ** (2 / 3)
    for h in opt['shifts']:
        V = {ph: P[ph]['dV'] * int(np.count_nonzero(P[ph]['rho'] < h)) for ph in PHASES}
        d_exact = ef(V['ED'], V['ES']) - FV
        d337 = h * (1 - FV) * (P['ED']['A'] / KDO - P['ES']['A'] / KSO)
        d338 = h * cconst * (1 - FV) * KDO ** (-1 / 3) * (1 - (1 - FV) ** (-1 / 3))
        shift_rows.append({'dataset': case['dataset'], 'id': case['id'], 'grid': 'iso1' if opt['iso'] else 'native',
                           'h_mm': h, 'FV': FV, 'dFV_exact_pp': 100 * d_exact, 'dFV_337_pp': 100 * d337,
                           'dFV_338_pp': 100 * d338})
    return {'rows': rows, 'shift': shift_rows}


# ================================================================ Э3: автоматическая разметка ЛЖ

ROI_MARGIN = (5, 5, 0)   # по оси среза – только срезы эталонных ЛЖ и миокарда (без предсердий над основанием)
EPS = 1e-3


def _gmm2(v, iters=40):
    """Двухкомпонентная гауссова смесь по интенсивности (без разметки): тёмный и светлый класс."""
    mu = np.percentile(v, [30, 90]).astype(float)
    sd = np.array([v.std() / 2 + 1e-3] * 2); pi = np.array([0.5, 0.5])
    for _ in range(iters):
        lp = np.stack([np.log(pi[k]) - np.log(sd[k]) - (v - mu[k]) ** 2 / (2 * sd[k] ** 2) for k in range(2)])
        lp -= lp.max(0); w = np.exp(lp); w /= w.sum(0)
        nk = w.sum(1) + 1e-9
        mu = (w * v).sum(1) / nk
        sd = np.sqrt((w * (v - mu[:, None]) ** 2).sum(1) / nk) + 1e-3
        pi = nk / nk.sum()
    if mu[0] > mu[1]:
        mu, sd = mu[::-1], sd[::-1]
    return mu, sd


def _features(I, roi_shape):
    """Признаки оператора (2.6): отношение правдоподобий светлого (кровь) и тёмного (миокард) классов
    гауссовой интенсивностной модели с параметрами, оценёнными по самому исследованию без разметки
    (смесь по центральной части области интереса), и нормированные координаты в плоскости среза."""
    nx, ny = roi_shape[0], roi_shape[1]
    x = (np.arange(nx) - (nx - 1) / 2) / ((nx - 1) / 2)
    y = (np.arange(ny) - (ny - 1) / 2) / ((ny - 1) / 2)
    r2 = (x[:, None] ** 2 + y[None, :] ** 2)[:, :, None] * np.ones((1, 1, roi_shape[2]))
    mu, sd = _gmm2(I[r2 < 0.5])
    llr = (np.log(sd[0]) - np.log(sd[1]) - (I - mu[1]) ** 2 / (2 * sd[1] ** 2) + (I - mu[0]) ** 2 / (2 * sd[0] ** 2))
    llr = np.clip(llr, -20, 20)
    return np.stack([llr, I, r2, r2 * r2, llr * r2], axis=-1)


def _phase_roi(img, gt, lv, myo, with_img=False):
    """Область интереса: в плоскости среза – параллелепипед вокруг эталонных ЛЖ и миокарда с отступом
    5 вокселей; по оси среза – срезы, где эталон содержит ЛЖ (без предсердия в базальном срезе фазы КС)."""
    sl = dd.bbox((gt == lv) | (gt == myo), ROI_MARGIN)
    zs = np.nonzero((gt == lv).any(axis=(0, 1)))[0]
    sl = (sl[0], sl[1], slice(int(zs.min()), int(zs.max()) + 1))
    I = dd.normalize(img[sl].astype(np.float64))
    return (I, gt[sl] == lv, img[sl]) if with_img else (I, gt[sl] == lv)


def _P_lv(Fe, model):
    z = ((Fe - model['mu']) / model['sd']) @ model['w'] + model['b']
    return 1.0 / (1.0 + np.exp(-z))


def _segment(I, PL, sp, lam):
    P = np.stack([1 - PL, PL])
    D = -np.log(np.maximum(P, EPS))
    e26, e6 = oc.Edges(I.shape, sp, S=26), oc.Edges(I.shape, sp, S=6)
    sI = oc.sigma_I_estimate(I, e6)
    wb = oc.base_weights(I, e26, sigma_I=sI)
    Wk = oc.class_weights(wb, P, e26, sigma_P=0.3, mu_U=1.0)
    out = {}
    for l in np.atleast_1d(lam):
        pw = oc.potts2_pair_weights(Wk, float(l))
        u, _ = oc.mincut_potts2(D, pw, e26)
        out[float(l)] = u.astype(bool)
    return out


def _lcc(m, PL):
    lab_cc, n = ndi.label(m, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return m
    sums = ndi.sum(PL, lab_cc, index=np.arange(1, n + 1))
    return lab_cc == (1 + int(np.argmax(sums)))


def e3_samples(args):
    case, n_per, seed = args
    try:
        data, sp, lv, myo = dd.load_case(case)
    except Exception as e:  # noqa
        return {'error': f"{case['id']}: {e}"}
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for ph in PHASES:
        I, L = _phase_roi(*data[ph], lv, myo)
        Fe = _features(I, I.shape).reshape(-1, 5); y = L.ravel()
        k = rng.choice(len(y), size=min(n_per, len(y)), replace=False)
        X.append(Fe[k]); Y.append(y[k])
    return {'X': np.concatenate(X), 'Y': np.concatenate(Y)}


def fit_logistic(X, Y, l2=1e-4):
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd; y = Y.astype(float)
    def f(p):
        w, b = p[:-1], p[-1]
        t = Z @ w + b
        lo = np.logaddexp(0, t) - y * t
        s = 1 / (1 + np.exp(-t))
        g = np.concatenate([Z.T @ (s - y), [np.sum(s - y)]]) / len(y)
        return lo.mean() + l2 * (w @ w), g + np.concatenate([2 * l2 * w, [0]])
    res = optimize.minimize(f, np.zeros(Z.shape[1] + 1), jac=True, method='L-BFGS-B')
    return {'mu': mu, 'sd': sd, 'w': res.x[:-1], 'b': res.x[-1], 'loss': float(res.fun)}


def e3_case(args):
    case, model, lams, mode, opt = args
    try:
        data, sp, lv, myo = dd.load_case(case)
        ok_label, fr = dd.check_lv_label(data['ED'][1], lv, myo)
    except Exception as e:  # noqa
        return {'error': f"{case['id']}: {e}"}
    res = {'dataset': case['dataset'], 'id': case['id'], 'split': case.get('split', ''), 'group': case.get('group', ''),
           'vendor': case.get('vendor', ''), 'centre': case.get('centre', ''), 'part': case.get('part', ''),
           'label_check': ok_label, 'spacing': sp}
    dV = sp[0] * sp[1] * sp[2]
    rng = np.random.default_rng(opt['seed'])
    for ph in PHASES:
        I, Lref = _phase_roi(*data[ph], lv, myo)
        PL = _P_lv(_features(I, I.shape), model)
        segs = _segment(I, PL, sp, lams)
        if mode == 'tune':
            res[ph] = {l: oc.dice(_lcc(segs[l], PL) if opt.get('lcc', True) else segs[l], Lref) for l in segs}
            continue
        auto = segs[float(lams[0])]
        lab_cc, ncc0 = ndi.label(auto, structure=np.ones((3, 3, 3)))
        if opt.get('lcc', True) and ncc0 > 1:
            # ограничение связности класса ЛЖ (N_cc = 1): сохраняется 26-компонента с наибольшей суммой P
            sums = ndi.sum(PL, lab_cc, index=np.arange(1, ncc0 + 1))
            auto = lab_cc == (1 + int(np.argmax(sums)))
        U = np.minimum(PL, 1 - PL)
        r = {'V_ref': dV * Lref.sum(), 'V_auto': dV * auto.sum(), 'dice': oc.dice(auto, Lref),
             'ncc': int(ncc0),
             'A_ref': dd.area_est(Lref, sp), 'A_auto': dd.area_est(auto, sp),
             'sumPQ': float((PL * (1 - PL)).sum()), 'dV': dV}
        for t in opt['u_thr']:
            r[f'Am_{t}'] = dV * int(np.count_nonzero(auto & (U > t)))
            r[f'Ap_{t}'] = dV * int(np.count_nonzero(~auto & (U > t)))
        if mode == 'disp' and auto.any() and Lref.any():
            rho_a, rho_r = dd.sdf(auto, sp), dd.sdf(Lref, sp)
            B = np.argwhere(dd.surface_voxels(Lref))
            if len(B) > opt['max_pts']:
                B = B[rng.choice(len(B), opt['max_pts'], replace=False)]
            r['pts'] = (B * np.asarray(sp)).astype(np.float32)
            r['h'] = (rho_r[tuple(B.T)] - rho_a[tuple(B.T)]).astype(np.float32)  # 0 при совпадении масок
        res[ph] = r
    return res


def estimate_params(train_res, max_t=40.0, bin_w=1.0, min_dice=0.5, seed=0):
    """(3.41): sigma_u^2, sigma_c^2, A_кор по расхождениям автоматической разметки с эталоном."""
    rng = np.random.default_rng(seed)
    units, hbar = [], {}
    for r in train_res:
        for ph in PHASES:
            d = r.get(ph)
            if not d or 'h' not in d or d['dice'] < min_dice or len(d['h']) < 10:
                continue
            units.append((r['id'], ph, d)); hbar[(r['id'], ph)] = float(np.mean(d['h']))
    num = sum(float(((d['h'] - d['h'].mean()) ** 2).sum()) for _, _, d in units)
    den = sum(len(d['h']) - 1 for _, _, d in units)
    su2 = num / den
    nb = int(max_t / bin_w)
    s_prod, s_n = np.zeros(nb), np.zeros(nb)
    for _, _, d in units:
        k = np.arange(len(d['h']))
        if len(k) > 700:
            k = rng.choice(k, 700, replace=False)
        p, res = d['pts'][k].astype(np.float64), (d['h'][k] - d['h'].mean()).astype(np.float64)
        D = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
        iu = np.triu_indices(len(k), 1)
        t, pr = D[iu], (res[:, None] * res[None, :])[iu]
        b = (t / bin_w).astype(int); m = b < nb
        np.add.at(s_prod, b[m], pr[m]); np.add.at(s_n, b[m], 1)
    tc = (np.arange(nb) + 0.5) * bin_w
    corr = np.where(s_n > 0, s_prod / np.maximum(s_n, 1) / su2, np.nan)
    ok = np.isfinite(corr)
    def loss(L):
        return float(np.sum(s_n[ok] * (corr[ok] - np.exp(-tc[ok] ** 2 / (2 * L * L))) ** 2))
    Lk = optimize.minimize_scalar(loss, bounds=(0.3, 60.0), method='bounded').x
    Acor = 2 * math.pi * Lk * Lk
    hb = np.array([hbar[(i, ph)] for i, ph, _ in units])
    h_ph = {ph: float(np.mean([hbar[(i, p)] for i, p, _ in units if p == ph])) for ph in PHASES}
    A = np.array([d['A_ref'] for _, _, d in units])
    sc2 = max(0.0, float(np.var(hb, ddof=1)) - float(np.mean(su2 * Acor / A)))
    # второй способ: ковариация средних смещений в фазах КД и КС одного пациента (предположение 3.6)
    ids = sorted({i for i, _, _ in units if (i, 'ED') in hbar and (i, 'ES') in hbar})
    hd = np.array([hbar[(i, 'ED')] for i in ids]); hs = np.array([hbar[(i, 'ES')] for i in ids])
    cov = float(np.cov(hd, hs)[0, 1]) if len(ids) > 2 else np.nan
    rED_ES = float(np.corrcoef(hd, hs)[0, 1]) if len(ids) > 2 else np.nan
    return {'sigma_u2': su2, 'sigma_c2': sc2, 'sigma_c2_cov': max(cov, 0.0) if np.isfinite(cov) else np.nan,
            'L_kor': float(Lk), 'A_kor': Acor, 'h_mean': float(np.mean(hb)), 'n_units': len(units),
            'h_mean_ED': h_ph['ED'], 'h_mean_ES': h_ph['ES'],
            'n_pts': int(den + len(units)), 'r_hbar_ED_ES': rED_ES, 'n_pairs': len(ids),
            'corr_t': tc.tolist(), 'corr': [float(c) if np.isfinite(c) else None for c in corr],
            'corr_n': s_n.tolist()}


def e3_diag(args):
    """Рисунки срезов: эталон (зелёный) и автоматическая разметка (красный) для фаз КД и КС."""
    case, model, lam, opt, out = args
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    try:
        data, sp, lv, myo = dd.load_case(case)
    except Exception as e:  # noqa
        return f"{case['id']}: {e}"
    os.makedirs(out, exist_ok=True)
    for ph in PHASES:
        I, Lref = _phase_roi(*data[ph], lv, myo)
        PL = _P_lv(_features(I, I.shape), model)
        raw = _segment(I, PL, sp, [lam])[float(lam)]
        auto = _lcc(raw, PL) if opt.get('lcc', True) else raw
        nz = I.shape[2]; nc = min(nz, 4); nr = int(math.ceil(nz / nc))
        fig, axs = plt.subplots(nr, nc * 2, figsize=(2.0 * nc * 2, 2.0 * nr))
        axs = np.atleast_2d(axs)
        for k in range(nr * nc):
            a1, a2 = axs[k // nc, 2 * (k % nc)], axs[k // nc, 2 * (k % nc) + 1]
            for ax in (a1, a2):
                ax.axis('off')
            if k >= nz:
                continue
            a1.imshow(I[:, :, k].T, cmap='gray', vmin=0, vmax=1)
            if Lref[:, :, k].any():
                a1.contour(Lref[:, :, k].T, [0.5], colors='lime', linewidths=0.7)
            if raw[:, :, k].any():
                a1.contour(raw[:, :, k].T, [0.5], colors='orange', linewidths=0.5, linestyles='dotted')
            if auto[:, :, k].any():
                a1.contour(auto[:, :, k].T, [0.5], colors='red', linewidths=0.7)
            a2.imshow(PL[:, :, k].T, cmap='viridis', vmin=0, vmax=1)
            a1.set_title(f'срез {k}', fontsize=7)
        fig.suptitle(f"{case['dataset']} {case['id']} {ph}: зелёный – эталон, красный – авто, "
                     f"оранжевый пунктир – до связности; справа P", fontsize=8)
        fig.savefig(os.path.join(out, f"{case['dataset'].replace('&', '')}_{case['id']}_{ph}.png"), dpi=110,
                    bbox_inches='tight')
        plt.close(fig)
    return None


def evaluate_case(r, prm, u_thr):
    """Ошибки и аналитические СКО по трём вариантам для одного пациента."""
    D, S = r['ED'], r['ES']
    KDOr, KSOr, KDOa, KSOa = D['V_ref'], S['V_ref'], D['V_auto'], S['V_auto']
    out = {k: r.get(k, '') for k in ('dataset', 'id', 'split', 'group', 'vendor', 'centre', 'part', 'label_check')}
    out.update({'KDO_ref_ml': KDOr / 1e3, 'KSO_ref_ml': KSOr / 1e3, 'KDO_auto_ml': KDOa / 1e3,
                'KSO_auto_ml': KSOa / 1e3, 'dice_ED': D['dice'], 'dice_ES': S['dice'],
                'ncc_ED': D['ncc'], 'ncc_ES': S['ncc']})
    if KDOa <= 0 or KSOa <= 0 or KDOr <= 0:
        out['fail'] = True
        return out
    out['fail'] = False
    eD, eS = KDOa - KDOr, KSOa - KSOr
    eEF = ef(KDOa, KSOa) - ef(KDOr, KSOr)
    out.update({'e_KDO_ml': eD / 1e3, 'e_KSO_ml': eS / 1e3, 'e_UO_ml': (eD - eS) / 1e3, 'e_FV_pp': 100 * eEF})
    AD, AS = D['A_auto'], S['A_auto']
    hb = prm['h_mean']
    bias = {'KDO': AD * hb, 'KSO': AS * hb, 'UO': (AD - AS) * hb,
            'FV': hb * (1 - ef(KDOa, KSOa)) * (AD / KDOa - AS / KSOa)}
    out.update({f'bias_{k}': (v / 1e3 if k != 'FV' else 100 * v) for k, v in bias.items()})
    hD, hS = prm['h_mean_ED'], prm['h_mean_ES']
    bias2 = {'KDO': AD * hD, 'KSO': AS * hS, 'UO': AD * hD - AS * hS,
             'FV': (1 - ef(KDOa, KSOa)) * (AD * hD / KDOa - AS * hS / KSOa)}
    out.update({f'bias2_{k}': (v / 1e3 if k != 'FV' else 100 * v) for k, v in bias2.items()})
    th = prm['sigma_c2'] / (prm['sigma_c2'] + prm['sigma_u2'])
    var = {}
    var['a'] = analytic_boundary(AD, AS, KDOa, KSOa, prm['sigma_c2'], prm['sigma_u2'], prm['A_kor'])
    sb = {ph: math.sqrt(math.pi) * r[ph]['dV'] * r[ph]['sumPQ'] / max(r[ph]['A_auto'], 1e-9) for ph in PHASES}
    sD2 = AD * AD * th * sb['ED'] ** 2 + AD * prm['A_kor'] * (1 - th) * sb['ED'] ** 2
    sS2 = AS * AS * th * sb['ES'] ** 2 + AS * prm['A_kor'] * (1 - th) * sb['ES'] ** 2
    var['b'] = _propagate(sD2, sS2, AD * AS * th * sb['ED'] * sb['ES'], KDOa, KSOa)
    var['c'] = _propagate(D['dV'] ** 2 * D['sumPQ'], S['dV'] ** 2 * S['sumPQ'], 0.0, KDOa, KSOa)
    out['sigma_b_ED'], out['sigma_b_ES'] = sb['ED'], sb['ES']
    err = {'KDO': eD, 'KSO': eS, 'UO': eD - eS, 'FV': eEF}
    for v, a in var.items():
        for k, key in (('KDO', 'sD'), ('KSO', 'sS'), ('UO', 'sSV'), ('FV', 'sEF')):
            s = a[key]
            out[f's_{v}_{k}'] = s / 1e3 if k != 'FV' else 100 * s
            out[f'z_{v}_{k}'] = (err[k] - bias[k]) / s if s > 0 else np.nan
            out[f'z0_{v}_{k}'] = err[k] / s if s > 0 else np.nan
            out[f'zp_{v}_{k}'] = (err[k] - bias2[k]) / s if s > 0 else np.nan
        out[f'r_{v}'] = a['r']
    for t in u_thr:
        Dm, Dp = KDOa - D[f'Am_{t}'], KDOa + D[f'Ap_{t}']
        Sm, Sp = KSOa - S[f'Am_{t}'], KSOa + S[f'Ap_{t}']
        efm = 1 - Sp / Dm if Dm > 0 else -np.inf
        efp = 1 - Sm / Dp
        out[f'in_KDO_{t}'] = Dm <= KDOr <= Dp
        out[f'in_KSO_{t}'] = Sm <= KSOr <= Sp
        out[f'in_FV_{t}'] = efm <= ef(KDOr, KSOr) <= efp
        out[f'w_FV_{t}'] = 100 * (efp - efm) if np.isfinite(efm) else np.nan
    return out


def summarize_e3(rows, u_thr, nboot=2000, seed=0):
    """Сводка по группам: SD(z) с бутстреп-ДИ, покрытие |z| <= 1,96 с ДИ Клоппера – Пирсона."""
    rng = np.random.default_rng(seed)
    groups = {}
    for r in rows:
        if r.get('fail'):
            continue
        groups.setdefault(r['dataset'] + (' тест' if r['dataset'] == 'ACDC' else ''), []).append(r)
        if r['dataset'] == 'M&Ms' and r.get('vendor'):
            groups.setdefault('M&Ms, ' + r['vendor'], []).append(r)
        if r['dataset'] == 'ACDC' and r.get('group'):
            groups.setdefault('ACDC, ' + r['group'], []).append(r)
    out = []
    for g, rs in groups.items():
        n = len(rs)
        base = {'group': g, 'n': n,
                'dice_ED_med': float(np.median([r['dice_ED'] for r in rs])),
                'dice_ES_med': float(np.median([r['dice_ES'] for r in rs])),
                'e_FV_mean_pp': float(np.mean([r['e_FV_pp'] for r in rs])),
                'e_FV_sd_pp': float(np.std([r['e_FV_pp'] for r in rs], ddof=1)) if n > 1 else np.nan,
                'e_FV_med_pp': float(np.median([r['e_FV_pp'] for r in rs])),
                'bias_FV_mean_pp': float(np.mean([r['bias_FV'] for r in rs])),
                'bias2_FV_mean_pp': float(np.mean([r['bias2_FV'] for r in rs]))}
        for v in ('a', 'b', 'c'):
            for k in ('KDO', 'KSO', 'UO', 'FV'):
                for pre in ('z', 'z0', 'zp'):
                    z = np.array([r[f'{pre}_{v}_{k}'] for r in rs], dtype=float)
                    z = z[np.isfinite(z)]
                    if len(z) < 3:
                        continue
                    sd = float(np.std(z, ddof=1))
                    bs = [np.std(rng.choice(z, len(z)), ddof=1) for _ in range(nboot)]
                    cov = int(np.sum(np.abs(z) <= 1.96))
                    lo, hi = _cp(cov, len(z))
                    base[f'{pre}_{v}_{k}_sd'] = sd
                    base[f'{pre}_{v}_{k}_sd_ci'] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
                    base[f'{pre}_{v}_{k}_cov'] = cov / len(z)
                    base[f'{pre}_{v}_{k}_cov_ci'] = (lo, hi)
        for t in u_thr:
            for k in ('KDO', 'KSO', 'FV'):
                c = int(np.sum([bool(r[f'in_{k}_{t}']) for r in rs]))
                base[f'int_{k}_{t}'] = c / n
                base[f'int_{k}_{t}_ci'] = _cp(c, n)
            base[f'int_wFV_{t}_med'] = float(np.nanmedian([r[f'w_FV_{t}'] for r in rs]))
        out.append(base)
    return out


def _cp(k, n, a=0.05):
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def pmap(fn, items, workers):
    if workers <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items, chunksize=1))
