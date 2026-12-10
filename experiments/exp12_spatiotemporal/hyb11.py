"""Дискретный этап гибридной модели и показатели разделов 5.1, 5.4, 5.5 (выполняются в рабочих процессах,
без PyTorch).

Поле принадлежности алгоритма 4.1 - ȳ (выход слоя, подраздел 5.3.4); стоимости D = -ln(ȳ + ε) (2.38);
веса (2.12) по нормированной интенсивности и ȳ с параметрами σ_I, σ_P, μ_U; граф сердца статьи 7 (Р65).
Область Ω_ROI - параллелепипед наибольшей 26-компоненты переднего плана argmax ȳ с отступом 10 вокселей
(15 мм) в плоскости и 1 срез поперёк (эталон не используется).
"""
import math

import numpy as np
from scipy import ndimage as ndi

import calib10 as K10
import data8 as d8
import data10 as d10
import exp8 as X8
import og8_core as C
import ogr10 as O

LV, MYO, RV = 1, 2, 3
KC = 4
EPS = 1e-3
ST26 = np.ones((3, 3, 3), bool)
MU_U = 1.0


# ------------------------------------------------------------------ область и поля

def roi_from(ybar, mxy=10, mz=1):
    fg = ybar.argmax(0) > 0
    lab, nl = ndi.label(fg, ST26)
    if nl == 0:
        return None
    sz = ndi.sum(np.ones_like(lab), lab, range(1, nl + 1))
    m = lab == (1 + int(np.argmax(sz)))
    idx = np.argwhere(m)
    lo = np.maximum(idx.min(0) - [mxy, mxy, mz], 0)
    hi = np.minimum(idx.max(0) + [mxy, mxy, mz] + 1, m.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def rep(In, P, sp, sigma_I, sigma_P):
    D = -np.log(P.astype(np.float64) + EPS)
    W = d8.weights(In.astype(np.float64), P.astype(np.float64), sp, sigma_I, sigma_P=sigma_P, mu_U=MU_U)
    return D, W


def coarse(In, P, sp, gt=None):
    """Грубый уровень (5.15): огрубление в плоскости среза в 2 раза (поле - среднее по блокам)."""
    I2, L2, sp2 = d10._downsample(In.astype(np.float64), gt, sp, 2)
    sh = (I2.shape[0] * 2, I2.shape[1] * 2, I2.shape[2])
    P2 = P[:, :sh[0], :sh[1], :].reshape(P.shape[0], sh[0] // 2, 2, sh[1] // 2, 2, sh[2]).mean(axis=(2, 4))
    return I2, P2, sp2, L2


def embed(u_roi, roi, shape):
    u = np.zeros(shape, np.int64)
    u[roi] = u_roi
    return u


def solve_restore(In, P, sp, th):
    """Алгоритм 4.1 с начальным приближением подраздела 4.1.2; th = (σ_I, σ_P, λ_gr)."""
    g = O.graph(sp)
    D, W = rep(In, P, sp, th[0], th[1])
    u, E, stat, fixed = O.solve(D, W, P, g, th[2])
    return u, E, stat, fixed, g, D, W


# ------------------------------------------------------------------ ограничения графа

def violations(u, sp):
    """Жёсткие ограничения графа сердца (n_ж = 6): наличие ЛЖ, миокарда ЛЖ, ПЖ; раздельность ЛЖ - ПЖ на S_отн;
    смежность миокарда ЛЖ с ЛЖ и с ПЖ (S_отн ∩ S_6). Также число 26-компонент классов и c_конт (5.32)."""
    g = O.graph(sp)
    n = u.shape
    pres = [bool((u == k).any()) for k in (LV, MYO, RV)]
    contact = np.zeros(n, bool)
    adj = {LV: False, RV: False}
    pair = False
    for o, s in enumerate(C.OFFS):
        si, sj = d8._pair_slices(n, s)
        a, b = u[si], u[sj]
        f = ((a == LV) & (b == RV)) | ((a == RV) & (b == LV))
        contact[si] |= f
        if g.rel[o] and f.any():
            pair = True
        if g.adjoff[o]:
            for k in (LV, RV):
                if not adj[k] and (((a == MYO) & (b == k)).any()):
                    adj[k] = True
    nv = (3 - sum(pres)) + int(pair) + int(not adj[LV]) + int(not adj[RV])
    ncc = X8.ncc_all(u, KC)
    return {"n_viol": nv, "miss": int(3 - sum(pres)), "pair": int(pair), "adj_LV": int(adj[LV]),
            "adj_RV": int(adj[RV]), "c_top": nv / 6.0, "c_cont": float(contact.mean()),
            "ncc_LV": int(ncc[LV]), "ncc_MYO": int(ncc[MYO]), "ncc_RV": int(ncc[RV])}


def quality(u, gt, sp):
    return K10.quality(u, {"gt": gt, "spacing": sp})


def failure_label(q, viol, thr):
    quant = any(q[f"dice_{c}"] < thr["dice"] or not (q[f"hd95_{c}"] <= thr["hd95"]) or q[f"vol_err_{c}"] > thr["vol"]
                for c in ("LV", "MYO", "RV"))
    struct = viol["n_viol"] > 0
    return int(quant or struct), int(quant), int(struct)


# ------------------------------------------------------------------ задание: одно исследование (разделы 5.3-5.5)

def task_study(d):
    sp, th, roi = d["spacing"], d["theta"], d["roi"]
    gt = d["gt"]
    shape = gt.shape
    out = {"id": d["id"], "dataset": d["dataset"], "vendor": d["vendor"], "part": d["part"]}
    out.update({k: d[k] for k in ("it_mean", "it_max", "LF_bound", "LF_emp", "lhs528", "rhs528", "rhs528_emp")})
    for tag, u in (("net", d["u_net"]), ("layer", d["u_layer"])):
        q = quality(u, gt, sp); v = violations(u, sp)
        out.update({f"{tag}_{k}": x for k, x in q.items()}); out.update({f"{tag}_{k}": v[k] for k in ("n_viol", "ncc_LV", "ncc_MYO", "ncc_RV")})
    if roi is None:
        out["roi_empty"] = 1
        return out
    out["roi_empty"] = 0
    In, yb, Pb = d["In"], d["ybar"], d["Pbar"]
    out["n_roi"] = int(In.size)
    vox = sp[0] * sp[1] * sp[2] / 1000.0
    # гибрид: алгоритм 4.1 с полем ȳ
    u, E, stat, fixed, g, D, W = solve_restore(In, yb, sp, th)
    ok = u is not None
    out["hyb_init_ok"] = int(ok)
    if not ok:
        u = np.zeros(In.shape, np.int64)
    uf = embed(u, roi, shape)
    q = quality(uf, gt, sp); v = violations(uf, sp)
    out.update({f"hyb_{k}": x for k, x in q.items()}); out.update({f"hyb_{k}": v[k] for k in ("n_viol", "ncc_LV", "ncc_MYO", "ncc_RV")})
    out["hyb_stationary"] = int(bool(stat)) if ok else 0
    # сеть + алгоритм 4.1 (без слоя)
    u2, _, _, _, _, _, _ = solve_restore(In, Pb, sp, th)
    out["netogr_init_ok"] = int(u2 is not None)
    u2f = embed(u2 if u2 is not None else np.zeros(In.shape, np.int64), roi, shape)
    q = quality(u2f, gt, sp); v = violations(u2f, sp)
    out.update({f"netogr_{k}": x for k, x in q.items()}); out.update({f"netogr_{k}": v[k] for k in ("n_viol", "ncc_LV", "ncc_MYO", "ncc_RV")})
    gtr = gt[roi]
    # калибровка: ECE (1.13) до и после (5.29) по вокселям Ω_ROI
    nb = 15
    for tag, Y in (("ybar", yb), ("ykal", d["ykal"])):
        conf = Y.max(0).ravel(); acc = (Y.argmax(0) == gtr).ravel()
        b = np.minimum((conf * nb).astype(int), nb - 1)
        out[f"ece_{tag}_n"] = np.bincount(b, minlength=nb).tolist()
        out[f"ece_{tag}_c"] = np.bincount(b, conf, minlength=nb).tolist()
        out[f"ece_{tag}_a"] = np.bincount(b, acc.astype(float), minlength=nb).tolist()
    # сертификат (5.30), утверждение 5.8, разброс объёмов (5.31), покрытие интервалов (замечание 5.1)
    if ok:
        rel = ~fixed
        th1 = O.theta_field(yb)
        m = O.margins(u, D, W, th1, g, th[2], rel)
        Nst, areas, viol58, vols = 0, [], 0, []
        for tau in range(d["ystar"].shape[0]):
            ys = d["ystar"][tau]
            D2 = -np.log(ys.astype(np.float64) + EPS)
            beta = O.beta_field(D, W, D2, W, th[2], float(g.A.max()))
            Vs = rel & (m <= beta + np.abs(th1 - O.theta_field(ys)))
            areas.append(int(Vs.sum()))
            ut, _ = X8.run_ogr(u, g, D2, W, ys, O.CFG, th[2], fixed=fixed)
            if not Vs.any():
                Nst += 1
                if not np.array_equal(ut, u):
                    viol58 += 1
            vols.append([float((ut == k).sum()) * vox for k in (LV, MYO, RV)])
        vols = np.array(vols)
        out["N_ust"] = Nst; out["N_MC"] = int(d["ystar"].shape[0])
        out["V_area_mean"] = float(np.mean(areas)) / max(int(rel.sum()), 1)
        out["viol_5_8"] = viol58
        yk = d["ykal"]
        for j, (k, c) in enumerate(((LV, "LV"), (MYO, "MYO"), (RV, "RV"))):
            Vu = float((u == k).sum()) * vox
            Vg = float((gt == k).sum()) * vox
            s_ens = float(vols[:, j].std(ddof=1)) if len(vols) > 1 else 0.0
            p = yk[k].astype(np.float64)
            s_fld = math.sqrt(float((p * (1 - p)).sum())) * vox                  # (3.27): независимые воксели
            s_tot = math.sqrt(s_fld ** 2 + s_ens ** 2)
            out[f"V_{c}"] = Vu; out[f"Vgt_{c}"] = Vg
            out[f"sV_ens_{c}"] = s_ens; out[f"sV_fld_{c}"] = s_fld
            for nm, s in (("ens", s_ens), ("fld", s_fld), ("tot", s_tot)):
                out[f"cov_{nm}_{c}"] = int(abs(Vu - Vg) <= 1.96 * s)
    # признаки отказа (5.32)-(5.34) для входной разметки u_вх = argmax P̄ (нейросетевое средство)
    uin = d["u_net"][roi].astype(np.int64)
    vin = violations(uin, sp)
    out["c_top"], out["c_cont"] = vin["c_top"], vin["c_cont"]
    gP = O.graph(sp)
    DP, WP = rep(In, Pb, sp, th[0], th[1])
    lam = th[2]
    inLA = X8.in_LA(uin, gP, DP, WP, lam)[0]
    ut = uin if inLA else d8.restore(-np.eye(KC)[uin].transpose(3, 0, 1, 2).astype(np.float64), gP)
    if ut is not None and not X8.in_LA(ut, gP, DP, WP, lam)[0]:
        ut = None
    if ut is None:
        out.update({"c_rsh": 1.0, "c_en": float("nan"), "c_en_cert": float("nan")})
    else:
        fx = O.fixed_mask(ut, Pb)
        uog, _ = X8.run_ogr(ut, gP, DP, WP, Pb, O.CFG, lam, fixed=fx)
        Et = X8.energy(ut, gP, DP, WP, lam)[0]
        Eog = X8.energy(uog, gP, DP, WP, lam)[0]
        den = int(((uin != 0) | (uog != 0)).sum())
        out["c_rsh"] = float((uog != uin).sum()) / max(den, 1)
        out["c_en"] = (Et - Eog) / In.size
        cfg = dict(X8.CFG); cfg["lb_sweeps"] = d["lb_sweeps"]
        lb = X8.lower_bound(gP, DP, WP, lam, cfg)
        LB = X8.gap_info(uog, Eog, lb, gP, lam, float("nan"))["LB"]
        out["c_en_cert"] = (Et - LB) / In.size
        out["lb_sweeps_done"] = lb["sweeps"]
    if ok:
        out["c_ust"] = 1.0 - out["N_ust"] / out["N_MC"]
    Pf = d["Pbar_full"]
    fgm = d["u_net"] != 0
    U = 1.0 - Pf.max(0)
    H = -(Pf * np.log(np.clip(Pf, 1e-12, 1))).sum(0) / math.log(KC)
    out["mean_U"] = float(U[fgm].mean()) if fgm.any() else 1.0
    out["mean_H"] = float(H[fgm].mean()) if fgm.any() else 1.0
    zs = []
    for k, c in ((LV, "LV"), (MYO, "MYO"), (RV, "RV")):
        mu, sd = d["ref_vol"][c]
        zs.append(abs(float((d["u_net"] == k).sum()) * vox - mu) / sd)
    out["c_V"] = max(zs)
    qn = {k[4:]: out[k] for k in out if k.startswith("net_") and (k[4:].startswith(("dice_", "hd95_", "vol_err_")))}
    vn = {"n_viol": out["net_n_viol"]}
    out["fail"], out["fail_quant"], out["fail_struct"] = failure_label(qn, vn, d["thr"])
    return out


# ------------------------------------------------------------------ задания самокалибровки (разделы 5.1, 5.2)

def task_crit(d):
    """Критерии (5.3)-(5.6) для одного объёма: d["In"], d["P"] - списки по n = 0..n_ш (n = 0 - исходный объём)."""
    sp, th = d["spacing"], d["theta"]
    Ins, Ps = d["In"], d["P"]
    gt = d.get("gt")
    if d.get("coarse"):
        L = []
        for i in range(len(Ins)):
            I2, P2, sp2, g2 = coarse(Ins[i], Ps[i], sp, gt if i == 0 else None)
            L.append((I2, P2, g2))
        Ins = [x[0] for x in L]; Ps = [x[1] for x in L]; sp = sp2
        gt = L[0][2] if gt is not None else None
    out = {}
    if Ins[0] is None:
        out.update({c: 1.0 for c in K10.CRIT}); out["dice"] = 0.0
        return out
    g = O.graph(sp)
    lam = th[2]
    D, W = rep(Ins[0], Ps[0], sp, th[0], th[1])
    uhat, ut, ok = O.init(D, W, g, lam)
    if not ok:
        out.update({c: 1.0 for c in K10.CRIT}); out["dice"] = 0.0
        return out
    out["J_rest"] = float((ut != uhat).mean())
    u, E, stat, fixed = O.solve(D, W, Ps[0], g, lam, u0=ut)
    ncc = X8.ncc_all(u, KC)
    out["J_soft"] = float(np.mean([ncc[k] > 1 for k in (LV, MYO, RV)]))
    th1 = O.theta_field(Ps[0]); rel = ~fixed
    m = O.margins(u, D, W, th1, g, lam, rel)
    rs, rm = [], []
    for n in range(1, len(Ins)):
        D2, W2 = rep(Ins[n], Ps[n], sp, th[0], th[1])
        u2, E2, _, _ = O.solve(D2, W2, Ps[n], g, lam, u0=u, fixed=fixed)
        dap = O.delta_apr(D, W, D2, W2, lam, float(g.A.max()))
        dE = abs(E2 - E)
        rs.append(0.0 if dap == 0 and dE == 0 else min(1.0, dE / dap if dap > 0 else 1.0))
        beta = O.beta_field(D, W, D2, W2, lam, float(g.A.max()))
        Vset = rel & (m <= beta + np.abs(th1 - O.theta_field(Ps[n])))
        rm.append(float(Vset.sum()) / max(int(rel.sum()), 1))
    out["J_stab"] = float(np.mean(rs)) if rs else 0.0
    out["J_marg"] = float(np.mean(rm)) if rm else 0.0
    if gt is not None:
        out["dice"] = d10_dice(u, gt, d.get("gt_out", 0))
    return out


def d10_dice(u_roi, gt_roi, gt_out):
    """Средний Dice по классам в кадре; gt_out[k] - число вокселей эталона класса k вне Ω_ROI."""
    ds = []
    for j, k in enumerate((LV, MYO, RV)):
        a, b = u_roi == k, gt_roi == k
        go = gt_out[j] if gt_out else 0
        s = a.sum() + b.sum() + go
        ds.append(2.0 * (a & b).sum() / s if s else float("nan"))
    return float(np.nanmean(ds))


def task_seg(d):
    """Результат гибридной модели и качество в кадре (для «оракула» и оценки вариантов)."""
    sp, th, roi = d["spacing"], d["theta"], d["roi"]
    gt = d["gt"]
    if roi is None:
        u = np.zeros(gt.shape, np.int64)
    else:
        In, P = d["In"], d["P"]
        if d.get("coarse"):
            In, P, sp2, _ = coarse(In, P, sp)
            u, *_ = solve_restore(In, P, sp2, th)
            if u is not None:
                u = np.repeat(np.repeat(u, 2, 0), 2, 1)
                full = np.zeros(d["In"].shape, np.int64)
                full[:u.shape[0], :u.shape[1]] = u
                u = full
        else:
            u, *_ = solve_restore(In, P, sp, th)
        u = embed(u if u is not None else np.zeros(d["In"].shape, np.int64), roi, gt.shape)
    q = quality(u, gt, d["spacing"])
    v = violations(u, d["spacing"])
    q["n_viol"] = v["n_viol"]
    q["id"] = d["id"]
    return q


def warmup():
    """Компиляция ядра numba до запуска рабочих процессов."""
    rng = np.random.default_rng(0)
    gt = np.zeros((16, 16, 4), np.int64)
    gt[3:13, 3:9, 1:3] = MYO; gt[5:11, 4:8, 1:3] = LV; gt[3:13, 10:14, 1:3] = RV
    P = np.full((KC,) + gt.shape, 0.05); P[gt, np.arange(16)[:, None, None], np.arange(16)[None, :, None], np.arange(4)[None, None, :]] = 0.85
    P /= P.sum(0, keepdims=True)
    In = rng.random(gt.shape)
    d = {"In": [In, In], "P": [P, P], "spacing": (1.5, 1.5, 8.0), "theta": (0.1, 0.3, 0.5)}
    task_crit(d)
