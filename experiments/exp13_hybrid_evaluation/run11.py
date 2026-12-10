"""Вычислительный эксперимент раздела 5.6: гибридная нейро-операторно-графовая модель на ACDC и M&Ms-1.

Этапы (результат каждого сохраняется; при повторном запуске готовые этапы пропускаются):
  S1 - обучение ансамбля N_MC двумерных U-Net через слой (5.20) на ACDC (пациенты 001-100);
       дополнительная сеть с обучаемым λ слоя и проекцией (5.26);
  S2 - проверка свойств слоя: симметрия (5.19), сжатие (5.22), (5.23), обратный проход (5.24), (5.25);
  S3 - профиль источника по ACDC: Θ_д^ист (настройка по разметке, Д9.4), веса ω̂ (5.9), T_кал (5.29);
  S4 - все исследования (ACDC, M&Ms-1): сеть, сеть + слой, сеть + алгоритм 4.1, гибрид; ECE, (5.28),
       сертификат (5.30) и проверка утверждения 5.8, (5.31), покрытие интервалов объёма; признаки (5.32)-(5.34);
  S5 - самокалибровка (алгоритм 5.1) по производителям M&Ms-1: без изменений / самокалибровка / оракул; τ_К;
  S6 - индекс риска отказа (5.36), порог (5.37), AUC; сравнение с индексом по U, H, c_V (утверждение 5.11);
  S7 - сводка summary.md.
Запуск: python run11.py --quick ; caffeinate -i python run11.py
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from collections import deque

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import calib10 as K10
import data11 as Dd
import hyb11 as Hb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("OG_DATA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
DEF_ACDC = os.path.join(DATA_ROOT, "ACDC")
DEF_MMS = os.path.join(DATA_ROOT, "MMS")

NET = {"base": 16, "epochs": 30, "batch": 16, "lr": 2e-3, "lam_layer": 0.4, "T": 1.0, "a_forb": 2.0,
       "sigma_I_layer": 0.1, "sigma_P_layer": 0.3, "mu_U": 1.0, "tol": 1e-4, "maxit": 60, "btol": 1e-4,
       "bmaxit": 60, "LF_max": 0.9, "n_mc": 5, "learn_lam": True}
FULL = {"net": NET, "seed": 2026, "n_acdc_calib": 20, "acdc_train_max": 100, "mms_max_pat": 0,
        "n_tgt_tun": 16, "n_sub": 8, "n_tgt_ctl": 40, "n_set": 32,
        "n_pop": 10, "n_gen": 6, "n_eval": 40, "h_nm": 0.1, "dx": 0.01, "dJ": 1e-4, "c_mut": 0.7, "p_cross": 0.9,
        "n_noise": 2, "c_noise": 0.5, "lb_sweeps": 300,
        "thr": {"dice": 0.7, "hd95": 20.0, "vol": 0.3}, "S_target": 0.9, "lam_R": 1.0, "n_boot": 1000}
QUICK = dict(FULL, net=dict(NET, base=8, epochs=6, n_mc=2, learn_lam=False), n_acdc_calib=2, acdc_train_max=4,
             mms_max_pat=4, n_tgt_tun=2, n_sub=2, n_tgt_ctl=2, n_set=4, n_pop=4, n_gen=1, n_eval=6, n_noise=1,
             lb_sweeps=20, n_boot=50)

NAMES = ["q_lo", "q_hi", "sigma_I", "sigma_P", "lam_gr"]
LIN = [True, True, False, False, False]
LO = np.array([0.0, 90.0, 0.02, 0.05, 0.05])
HI = np.array([10.0, 100.0, 1.0, 2.0, 5.0])
TH0 = np.array([1.0, 99.0, 0.1, 0.3, 0.5])
RND = 10
OUT = None


# ------------------------------------------------------------------ служебные функции

def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def to_unit(th):
    return np.array([(th[j] - LO[j]) / (HI[j] - LO[j]) if LIN[j] else math.log(th[j] / LO[j]) / math.log(HI[j] / LO[j])
                     for j in range(len(th))])


def from_unit(x):
    return np.array([LO[j] + x[j] * (HI[j] - LO[j]) if LIN[j] else LO[j] * math.exp(x[j] * math.log(HI[j] / LO[j]))
                     for j in range(len(x))])


def jdump(obj, name):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=float)


def jload(name):
    p = os.path.join(OUT, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def write_rows(name, rows, append=False):
    p = os.path.join(OUT, name)
    if not rows:
        return
    keys = list(rows[0].keys())
    if append and os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            keys = next(csv.reader(f))
    new = not (append and os.path.exists(p))
    with open(p, "a" if append else "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})


def read_rows(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _safe(fn_name, d):
    try:
        return getattr(Hb, fn_name)(d)
    except Exception:
        return {"error": traceback.format_exc(), "id": d.get("id")}


def run_tasks(pool, fn_name, items, maxpend, on_result):
    pend = deque()
    for it in items:
        pend.append(pool.apply_async(_safe, (fn_name, it)))
        while len(pend) >= maxpend:
            on_result(pend.popleft().get())
    while pend:
        on_result(pend.popleft().get())


def pnum(p):
    digits = "".join(ch for ch in p if ch.isdigit())
    return int(digits) if digits else 0


# ------------------------------------------------------------------ модель (главный процесс)

class Model:
    def __init__(self, nets, dev, cfg, lam, Tkal=1.0):
        self.nets, self.dev, self.cfg, self.lam, self.Tkal = nets, dev, cfg, lam, Tkal

    def fields(self, V, qlo, qhi, n=0, seed=0, vidx=0, c_noise=0.5, members=False):
        import net11
        I = V["I"]
        if n > 0:
            rng = np.random.default_rng([seed, vidx, n])
            I = I + c_noise * V["sigma_n"] * rng.standard_normal(I.shape).astype(np.float32)
        In = Dd.normalize(I, qlo, qhi)
        f = net11.hybrid_fields(self.nets, In, self.dev, self.cfg, self.lam, want_members=members)
        f["In"] = In
        return f


def load_cases(cases, what=""):
    out = []
    for i, c in enumerate(cases):
        V = Dd.load(c)
        if V is not None:
            V["sigma_n"] = Dd.noise_level(V["I"])
            out.append(V)
        if (i + 1) % 50 == 0:
            log(f"  загружено {i + 1}/{len(cases)} {what}")
    return out


# ------------------------------------------------------------------ S1: обучение

def stage_train(cfg, train_cases, dev):
    import torch
    import net11
    nc = cfg["net"]
    mdir = os.path.join(OUT, "models")
    os.makedirs(mdir, exist_ok=True)
    seeds = list(range(1, nc["n_mc"] + 1)) + ([101] if nc["learn_lam"] else [])
    todo = [s for s in seeds if not os.path.exists(os.path.join(mdir, f"member{s}.pt"))]
    if todo:
        log(f"S1: загрузка {len(train_cases)} кадров ACDC для обучения")
        Vs = load_cases(train_cases, "кадров")
        X, Y = [], []
        for V in Vs:
            In = Dd.normalize(V["I"], 1.0, 99.0)
            for z in range(In.shape[2]):
                X.append(In[:, :, z]); Y.append(V["gt"][:, :, z])
        X = np.stack(X).astype(np.float32); Y = np.stack(Y).astype(np.int64)
        log(f"S1: {len(X)} срезов; устройство {dev}")
        for s in todo:
            t0 = time.time()
            net, lam, hist = net11.train_member(X, Y, s, nc, dev, log, learn_lam=(s == 101))
            net11.save_member(net, os.path.join(mdir, f"member{s}.pt"))
            jdump({"lam": lam, "hist": hist}, f"models/member{s}.json")
            log(f"S1: сеть {s} обучена за {time.time() - t0:.0f} с")
    nets = [net11.load_member(os.path.join(mdir, f"member{s}.pt"), nc["base"]).to(dev) for s in range(1, nc["n_mc"] + 1)]
    return nets


# ------------------------------------------------------------------ S2: свойства слоя

def stage_layer(cfg, nets, dev, Vs):
    import torch
    import layer11 as Lr
    if jload("s2_layer.json"):
        return
    nc = cfg["net"]
    V = Vs[0]
    In = Dd.normalize(V["I"], 1.0, 99.0)
    z = [k for k in range(In.shape[2]) if (V["gt"][:, :, k] > 0).any()][:2]
    c0 = np.argwhere(V["gt"] > 0)[:, :2].mean(0).astype(int)
    a0, b0 = [int(np.clip(c - 32, 0, In.shape[j] - 64)) for j, c in enumerate(c0)]
    x = torch.from_numpy(np.ascontiguousarray(np.moveaxis(In[:, :, z], 2, 0))).to(dev)
    gt = torch.from_numpy(np.ascontiguousarray(np.moveaxis(V["gt"][a0:a0 + 64, b0:b0 + 64][:, :, z], 2, 0))).to(dev)
    with torch.no_grad():
        P = torch.softmax(nets[0](x[:, None]), 1)[:, :, a0:a0 + 64, b0:b0 + 64].contiguous()
    # проверки - в двойной точности на центральном процессоре
    x = x[:, a0:a0 + 64, b0:b0 + 64].contiguous().cpu().double()
    P = P.cpu().double(); gt = gt.cpu(); dev = torch.device("cpu")
    A = Lr.heart_A(nc["a_forb"], dev).double()
    op = Lr.Operator(x, P, A, nc["sigma_I_layer"], nc["sigma_P_layer"], nc["mu_U"])
    lam, T = nc["lam_layer"], nc["T"]
    D = Lr.cost(P)
    g = torch.Generator().manual_seed(0)
    r = {}
    a = torch.rand(P.shape, generator=g, dtype=torch.float64); b = torch.rand(P.shape, generator=g, dtype=torch.float64)
    s1 = float((a * op.apply(b)).sum()); s2 = float((op.apply(a) * b).sum())
    r["sym_rel_err"] = abs(s1 - s2) / abs(s1)
    nrm = op.norm2(500)
    r["M_norm2_max"] = float(nrm.max()); r["A_inf"] = Lr.A_inf(A)
    LF = lam * float(nrm.max()) / (2 * T)
    r["LF_emp"] = LF; r["LF_bound"] = lam * Lr.A_inf(A) / (2 * T)
    ratios = []
    for _ in range(20):
        y1 = torch.softmax(4 * torch.randn(P.shape, generator=g, dtype=torch.float64), 1)
        y2 = torch.softmax(4 * torch.randn(P.shape, generator=g, dtype=torch.float64), 1)
        ratios.append(float((Lr.F_T(y1, D, op, lam, T) - Lr.F_T(y2, D, op, lam, T)).norm() / (y1 - y2).norm()))
    r["contraction_ratio_max"] = max(ratios); r["contraction_over_LF"] = max(ratios) / LF
    ystar, it, _ = Lr.solve(D, op, lam, T, tol=1e-12, maxit=2000)
    y = torch.softmax(-D / T, 1); worst = 0.0
    for t in range(60):
        yn = Lr.F_T(y, D, op, lam, T)
        bound = LF / (1 - LF) * float((yn - y).norm())
        act = float((yn - ystar).norm())
        if bound > 1e-9:
            worst = max(worst, act / bound)
        y = yn
    r["apost_523_max_ratio"] = worst
    r["it_to_1e-4"] = Lr.solve(D, op, lam, T, tol=1e-4, maxit=1000)[1]
    yv = ystar.clone().requires_grad_()
    E = torch.nn.functional.nll_loss(torch.log(yv.clamp_min(1e-8)), gt, reduction="sum")
    gE = torch.autograd.grad(E, yv)[0]
    z0 = ystar.clone().requires_grad_(); f0 = Lr.F_T(z0, D, op, lam, T)
    vjp = lambda v: torch.autograd.grad(f0, z0, v, retain_graph=True)[0]
    xi = gE.clone()
    for _ in range(3000):
        xi = vjp(xi) + gE
    xs = gE.clone(); rr = []
    for m in range(40):
        err = float((xs - xi).norm()); bnd = LF ** (m + 1) / (1 - LF) * float(gE.norm())
        rr.append(err / bnd if bnd > 1e-10 * float(gE.norm()) else 0.0)
        xs = vjp(xs) + gE
    r["bwd_525_max_ratio"] = max(rr)
    # градиент по D: обратный проход (5.24) и дифференцирование развёрнутых 150 итераций (фрагмент 64 x 64, 2 среза)
    Dv = D.clone().requires_grad_()
    st = {}
    zz = Lr.deq(Dv, op, lam, T, tol=1e-10, maxit=2000, btol=1e-12, bmaxit=3000, stats=st)
    E1 = torch.nn.functional.nll_loss(torch.log(zz.clamp_min(1e-8)), gt, reduction="sum")
    g1 = torch.autograd.grad(E1, Dv)[0]
    Dv2 = D.clone().requires_grad_()
    yy = torch.softmax(-Dv2 / T, 1)
    for _ in range(150):
        yy = Lr.F_T(yy, Dv2, op, lam, T)
    E2 = torch.nn.functional.nll_loss(torch.log(yy.clamp_min(1e-8)), gt, reduction="sum")
    g2 = torch.autograd.grad(E2, Dv2)[0]
    r["grad_rel_err_deq_vs_unrolled"] = float((g1 - g2).norm() / g2.norm())
    mj = jload("models/member101.json")
    if mj:
        h = mj["hist"]
        r["learn_lam_final"] = mj["lam"]; r["learn_lam_proj_steps"] = int(sum(e["n_proj"] for e in h))
        r["learn_lam_LF_bound_max"] = max(e["LF_bound"] for e in h)
        r["learn_lam_LF_max"] = nc["LF_max"]
    tr = [jload(f"models/member{s}.json") for s in range(1, nc["n_mc"] + 1)]
    if all(tr):
        r["train_fwd_it_last"] = float(np.mean([t["hist"][-1]["fwd_it"] for t in tr]))
        r["train_bwd_it_last"] = float(np.mean([t["hist"][-1]["bwd_it"] for t in tr]))
        r["train_time_s"] = float(np.sum([t["hist"][-1]["time_s"] for t in tr]))
    jdump(r, "s2_layer.json")
    log("S2: " + ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in r.items()))


# ------------------------------------------------------------------ задания для рабочих процессов

def crop_fields(f, roi, keys):
    return {k: (f[k][(slice(None),) + roi] if f[k].ndim == 4 else f[k][roi]) for k in keys}


def crit_items(model, Vs, th, cfg, coarse, want_gt):
    for i, V in enumerate(Vs):
        f0 = model.fields(V, th[0], th[1])
        roi = Hb.roi_from(f0["ybar"])
        if roi is None:
            yield {"In": [None], "P": [None], "spacing": V["spacing"], "theta": th[2:], "id": V["id"]}
            continue
        Ins, Ps = [f0["In"][roi]], [f0["ybar"][(slice(None),) + roi]]
        for n in range(1, cfg["n_noise"] + 1):
            fn = model.fields(V, th[0], th[1], n=n, seed=cfg["seed"], vidx=i, c_noise=cfg["c_noise"])
            Ins.append(fn["In"][roi]); Ps.append(fn["ybar"][(slice(None),) + roi])
        d = {"In": Ins, "P": Ps, "spacing": V["spacing"], "theta": tuple(th[2:]), "coarse": coarse, "id": V["id"]}
        if want_gt:
            gr = V["gt"][roi]
            d["gt"] = gr
            d["gt_out"] = [int((V["gt"] == k).sum() - (gr == k).sum()) for k in (1, 2, 3)]
        yield d


def seg_items(model, Vs, th, coarse=False):
    for V in Vs:
        f = model.fields(V, th[0], th[1])
        roi = Hb.roi_from(f["ybar"])
        d = {"gt": V["gt"], "spacing": V["spacing"], "theta": tuple(th[2:]), "roi": roi, "coarse": coarse, "id": V["id"]}
        if roi is not None:
            d["In"] = f["In"][roi]; d["P"] = f["ybar"][(slice(None),) + roi]
        yield d


def eval_crit(pool, model, Vs, th, cfg, coarse, w, nw, errs):
    rows = []
    run_tasks(pool, "task_crit", crit_items(model, Vs, th, cfg, coarse, False), nw + 1,
              lambda r: errs.append(r) if "error" in r else rows.append(r))
    return round(K10.composite(rows, w)[0], RND) if rows else 1.0


def eval_dice(pool, model, Vs, th, coarse, nw, errs):
    rows = []
    run_tasks(pool, "task_seg", seg_items(model, Vs, th, coarse), nw + 1,
              lambda r: errs.append(r) if "error" in r else rows.append(r))
    return round(1.0 - float(np.nanmean([r["dice"] for r in rows])), RND) if rows else 1.0


def opt_cfg(cfg):
    return {k: cfg[k] for k in ("n_pop", "n_gen", "n_eval", "h_nm", "dx", "dJ", "c_mut", "p_cross")}


class Progress:
    def __init__(self, tag, total):
        self.tag, self.total, self.n, self.t0 = tag, total, 0, time.time()

    def wrap(self, f):
        def g(x):
            v = f(x)
            self.n += 1
            if self.n % 5 == 0 or self.n == 1:
                el = time.time() - self.t0
                log(f"  {self.tag}: вычислений {self.n} из не более {self.total}, {el / 60:.1f} мин")
            return v
        return g


def grid_tau(pool, model, Vs, cfg, nw, errs, tag):
    X = K10.lhs(cfg["n_set"], len(NAMES), np.random.default_rng([cfg["seed"], 3]))
    Jm, dc = [], []
    for p, x in enumerate(X):
        th = from_unit(x)
        rows = []
        run_tasks(pool, "task_crit", crit_items(model, Vs, th, cfg, False, True), nw + 1,
                  lambda r: errs.append(r) if "error" in r else rows.append(r))
        Jm.append([np.mean([r[c] for r in rows]) for c in K10.CRIT]); dc.append(float(np.nanmean([r["dice"] for r in rows])))
        log(f"  {tag}: точка сетки {p + 1}/{len(X)}")
    return np.array(Jm), np.array(dc)


# ------------------------------------------------------------------ S3: профиль источника

def stage_source(cfg, model, pool, nw, Vcal):
    s = jload("s3_source.json")
    if s:
        return s
    errs = []
    rng = np.random.default_rng([cfg["seed"], 5])
    sub = [Vcal[i] for i in sorted(rng.permutation(len(Vcal))[: cfg["n_sub"]])]
    log(f"S3: настройка Θ_д^ист по разметке {len(sub)} кадров ACDC (алгоритм 5.1, 1 - Dice)")
    nmax = cfg["n_pop"] * (cfg["n_gen"] + 1)
    pc, pf = Progress("S3 грубый уровень", nmax), Progress("S3 исходный уровень", cfg["n_eval"])
    lg = {}
    x, J = K10.algorithm51(pf.wrap(lambda x: eval_dice(pool, model, sub, from_unit(x), False, nw, errs)),
                           pc.wrap(lambda x: eval_dice(pool, model, sub, from_unit(x), True, nw, errs)),
                           to_unit(TH0), cfg["seed"], opt_cfg(cfg), lg)
    th = from_unit(x)
    log("S3: Θ_д^ист: " + ", ".join(f"{n} = {v:.4g}" for n, v in zip(NAMES, th)))
    Jm, dc = grid_tau(pool, model, sub, cfg, nw, errs, "S3 веса")
    w, tau, _ = K10.choose_weights(Jm, dc)
    tau_m = {c: K10.kendall(-Jm[:, j], dc) for j, c in enumerate(K10.CRIT)}
    log(f"S3: ω̂ = {w.tolist()}, τ_К = {tau:.3f}")
    # T_кал (5.29) по Ω_ROI кадров калибровочной выборки ACDC
    from scipy.optimize import minimize_scalar
    LY, GT = [], []
    rng = np.random.default_rng([cfg["seed"], 29])
    for V in Vcal:
        f = model.fields(V, th[0], th[1])
        roi = Hb.roi_from(f["ybar"])
        if roi is None:
            continue
        Y = f["ybar"][(slice(None),) + roi].reshape(4, -1); G = V["gt"][roi].ravel()
        sel = rng.random(G.size) < 0.25
        LY.append(np.log(np.clip(Y[:, sel], 1e-12, 1)).T); GT.append(G[sel])
    LY = np.concatenate(LY); GT = np.concatenate(GT)

    def psi(b):
        Z = b * LY
        mx = Z.max(1, keepdims=True)
        return float((-(Z[np.arange(len(GT)), GT]) + (mx[:, 0] + np.log(np.exp(Z - mx).sum(1)))).sum())
    res = minimize_scalar(psi, bounds=(0.02, 50.0), method="bounded")
    Tk = 1.0 / res.x
    log(f"S3: T_кал = {Tk:.4f}")
    s = {"theta_src": th.tolist(), "J_src": J, "w": w.tolist(), "tau": tau, "tau_m": tau_m, "T_kal": Tk,
         "n_sub": len(sub), "n_cal": len(Vcal), "log": {k: v for k, v in lg.items() if k != "trace"},
         "grid": {"J": Jm.tolist(), "dice": dc.tolist()}, "errors": len(errs)}
    jdump(s, "s3_source.json")
    return s


# ------------------------------------------------------------------ S4: все исследования

def stage_studies(cfg, model, pool, nw, groups, src, ref_vol):
    done = {r["id"] for r in read_rows("s4_studies.csv")}
    th = np.array(src["theta_src"])
    tot = sum(len(g) for g in groups.values())
    cnt = [0]
    t0 = time.time()

    def items():
        for (ds, part), cases in groups.items():
            for c in cases:
                if c["id"] in done:
                    continue
                V = Dd.load(c)
                if V is None:
                    continue
                f = model.fields(V, th[0], th[1], members=True)
                roi = Hb.roi_from(f["ybar"])
                d = {"id": V["id"], "dataset": ds, "vendor": V["vendor"], "part": part, "spacing": V["spacing"],
                     "theta": tuple(th[2:]), "roi": roi, "gt": V["gt"],
                     "u_net": f["Pbar"].argmax(0).astype(np.int16), "u_layer": f["ybar"].argmax(0).astype(np.int16), "Pbar_full": f["Pbar"],
                     "lb_sweeps": cfg["lb_sweeps"], "thr": cfg["thr"], "ref_vol": ref_vol}
                d.update({k: f[k] for k in ("it_mean", "it_max", "LF_bound", "LF_emp", "lhs528", "rhs528", "rhs528_emp")})
                if roi is not None:
                    d["In"] = f["In"][roi]
                    d["ybar"] = f["ybar"][(slice(None),) + roi]
                    d["Pbar"] = f["Pbar"][(slice(None),) + roi]
                    d["ystar"] = f["ystar"][(slice(None), slice(None)) + roi]
                    ly = np.log(np.clip(d["ybar"], 1e-12, 1)) / model.Tkal
                    e = np.exp(ly - ly.max(0, keepdims=True))
                    d["ykal"] = e / e.sum(0, keepdims=True)
                yield d

    def on(r):
        cnt[0] += 1
        if "error" in r:
            log(f"  ОШИБКА {r.get('id')}: {r['error'].splitlines()[-1]}")
            with open(os.path.join(OUT, "errors.txt"), "a", encoding="utf-8") as f:
                f.write(r["error"] + "\n")
            return
        write_rows("s4_studies.csv", [r], append=True)
        if cnt[0] % 10 == 0:
            el = time.time() - t0
            log(f"  S4: {cnt[0] + len(done)}/{tot} исследований, {el / 60:.1f} мин")
    log(f"S4: исследований {tot}, уже готово {len(done)}")
    run_tasks(pool, "task_study", items(), 2 * nw, on)


# ------------------------------------------------------------------ S5: самокалибровка по производителям

def stage_selfcal(cfg, model, pool, nw, vendor, calib_cases, ctl_cases, src):
    fn = f"s5_{''.join(ch if ch.isalnum() else '_' for ch in vendor)}.json"
    s = jload(fn)
    if s:
        return s
    errs = []
    rng = np.random.default_rng([cfg["seed"], 11])
    tun = [calib_cases[i] for i in sorted(rng.permutation(len(calib_cases))[: cfg["n_tgt_tun"]])]
    T = load_cases(tun)
    sub = [T[i] for i in sorted(rng.permutation(len(T))[: cfg["n_sub"]])]
    rng2 = np.random.default_rng([cfg["seed"], 12])
    ctl = [ctl_cases[i] for i in sorted(rng2.permutation(len(ctl_cases))[: cfg["n_tgt_ctl"]])]
    C = load_cases(ctl)
    th0 = np.array(src["theta_src"]); w = np.array(src["w"])
    nmax = cfg["n_pop"] * (cfg["n_gen"] + 1)
    log(f"S5 {vendor}: самокалибровка по {len(sub)} неразмеченным кадрам")
    lg1 = {}
    t1 = time.time()
    pf, pc = Progress(f"S5 {vendor} самокалибровка", cfg["n_eval"]), Progress(f"S5 {vendor} самокалибровка, грубый уровень", nmax)
    xs, Js = K10.algorithm51(pf.wrap(lambda x: eval_crit(pool, model, sub, from_unit(x), cfg, False, w, nw, errs)),
                             pc.wrap(lambda x: eval_crit(pool, model, sub, from_unit(x), cfg, True, w, nw, errs)),
                             to_unit(th0), cfg["seed"], opt_cfg(cfg), lg1)
    t_sc = time.time() - t1
    log(f"S5 {vendor}: оракул")
    lg2 = {}
    t1 = time.time()
    xo, Jo = K10.algorithm51(lambda x: eval_dice(pool, model, sub, from_unit(x), False, nw, errs),
                             lambda x: eval_dice(pool, model, sub, from_unit(x), True, nw, errs),
                             to_unit(th0), cfg["seed"], opt_cfg(cfg), lg2)
    t_or = time.time() - t1
    th_sc, th_or = from_unit(xs), from_unit(xo)
    rows = []
    for th, tag in ((th0, "без изменений"), (th_sc, "самокалибровка"), (th_or, "оракул")):
        def on(r, tag=tag):
            if "error" in r:
                errs.append(r)
            else:
                r["variant"] = tag; r["vendor"] = vendor; rows.append(r)
        run_tasks(pool, "task_seg", seg_items(model, C, th), nw + 1, on)
    log(f"S5 {vendor}: τ_К на точках Π_Θ")
    Jm, dc = grid_tau(pool, model, sub, cfg, nw, errs, f"S5 {vendor} τ_К")
    s = {"vendor": vendor, "n_sub": len(sub), "n_ctl": len(C), "theta_src": th0.tolist(), "theta_sc": th_sc.tolist(),
         "theta_or": th_or.tolist(), "J_sc": Js, "J_or": Jo, "time_sc_s": t_sc, "time_or_s": t_or,
         "sc_log": {k: v for k, v in lg1.items() if k != "trace"}, "or_log": {k: v for k, v in lg2.items() if k != "trace"},
         "rows": rows, "tau_m": {c: K10.kendall(-Jm[:, j], dc) for j, c in enumerate(K10.CRIT)},
         "tau_J": K10.kendall(-(Jm @ w), dc), "errors": len(errs)}
    jdump(s, fn)
    log(f"S5 {vendor}: готово")
    return s


# ------------------------------------------------------------------ S6: обнаружение отказов

FEAT_OG = ["c_top", "c_cont", "c_rsh", "c_en", "c_en_cert", "c_ust"]
FEAT_ADD = ["mean_U", "mean_H", "c_V"]


def _fit_logit(X, y, lam):
    from scipy.optimize import minimize
    n, m = X.shape

    def f(wb):
        w, b = wb[:m], wb[m]
        z = X @ w + b
        nll = np.sum(np.logaddexp(0, z) - y * z)
        p = 1 / (1 + np.exp(-z))
        gw = X.T @ (p - y) + 2 * lam * w
        return nll + lam * w @ w, np.concatenate([gw, [np.sum(p - y)]])
    r = minimize(f, np.zeros(m + 1), jac=True, method="L-BFGS-B")
    return r.x[:m], r.x[m]


def _auc(s, y):
    from scipy.stats import rankdata
    y = np.asarray(y); s = np.asarray(s)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _ap(s, y):
    o = np.argsort(-s); y = np.asarray(y)[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def stage_failure(cfg):
    rows = read_rows("s4_studies.csv")
    if not rows:
        return None
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else float("nan")
    cal = [r for r in rows if r["part"] == "calib"]; ctl = [r for r in rows if r["part"] == "control"]
    out = {"n_cal": len(cal), "n_ctl": len(ctl),
           "fail_rate_cal": float(np.mean([f(r, "fail") for r in cal])) if cal else float("nan"),
           "fail_rate_ctl": float(np.mean([f(r, "fail") for r in ctl])) if ctl else float("nan")}
    rng = np.random.default_rng([cfg["seed"], 36])
    for name, feats in (("полный", FEAT_OG + FEAT_ADD), ("операторно-графовые", FEAT_OG), ("только U, H, c_V", FEAT_ADD)):
        Xc = np.array([[f(r, k) for k in feats] for r in cal]); yc = np.array([f(r, "fail") for r in cal])
        Xt = np.array([[f(r, k) for k in feats] for r in ctl]); yt = np.array([f(r, "fail") for r in ctl])
        if len(Xc) < 4 or yc.sum() == 0 or yc.sum() == len(yc):
            out[name] = {"error": "мало отказов в калибровочной выборке"}
            continue
        fill = np.nanmax(Xc, 0)
        Xc = np.where(np.isnan(Xc), fill, Xc); Xt = np.where(np.isnan(Xt), fill, Xt)
        mu, sd = Xc.mean(0), Xc.std(0) + 1e-12
        Zc, Zt = (Xc - mu) / sd, (Xt - mu) / sd
        w, b = _fit_logit(Zc, yc, cfg["lam_R"])
        Rc = 1 / (1 + np.exp(-(Zc @ w + b))); Rt = 1 / (1 + np.exp(-(Zt @ w + b)))
        cand = np.sort(np.unique(Rc))[::-1]
        Rp = 0.0
        for R in cand:
            if yc.sum() and (Rc[yc == 1] >= R).mean() >= cfg["S_target"]:
                Rp = float(R); break
        boots = []
        for _ in range(cfg["n_boot"]):
            i = rng.integers(0, len(yt), len(yt))
            boots.append(_auc(Rt[i], yt[i]))
        boots = np.array([v for v in boots if v == v])
        qmask = np.array([f(r, "fail_struct") == 0 for r in ctl])
        yq = np.array([f(r, "fail_quant") for r in ctl])
        out[name] = {"features": feats, "w": dict(zip(feats, w.tolist())), "b": b, "R_thr": Rp,
                     "auc": _auc(Rt, yt), "auc_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if len(boots) else None,
                     "ap": _ap(Rt, yt), "sens": float((Rt[yt == 1] >= Rp).mean()) if yt.sum() else float("nan"),
                     "spec": float((Rt[yt == 0] < Rp).mean()) if (yt == 0).sum() else float("nan"),
                     "share_checked": float((Rt >= Rp).mean()),
                     "auc_quant_only": _auc(Rt[qmask], yq[qmask]) if qmask.sum() else float("nan")}
    jdump(out, "s6_failure.json")
    return out


# ------------------------------------------------------------------ S7: сводка

def fmt(x, d=3):
    try:
        x = float(x)
    except Exception:
        return str(x)
    return "–" if not math.isfinite(x) else f"{x:.{d}f}"


def summary(cfg, info):
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    from scipy.stats import spearmanr, wilcoxon
    L = ["# Эксперимент раздела 5.6: гибридная модель (og_exp11)", "",
         f"Данные: {json.dumps(info, ensure_ascii=False)}", ""]
    s2 = jload("s2_layer.json")
    if s2:
        L += ["## Свойства слоя (5.19)-(5.26)", ""] + [f"- {k}: {fmt(v, 6) if isinstance(v, float) else v}" for k, v in s2.items()] + [""]
    s3 = jload("s3_source.json")
    if s3:
        L += ["## Профиль источника (ACDC)", "",
              "Θ_д^ист: " + ", ".join(f"{n} = {v:.4g}" for n, v in zip(NAMES, s3["theta_src"])),
              f"ω̂ ({'/'.join(K10.CRIT)}): {', '.join(f'{v:.2f}' for v in s3['w'])}; τ_К = {fmt(s3['tau'])}; "
              f"τ_К по критериям: {', '.join(f'{k} {fmt(v)}' for k, v in s3['tau_m'].items())}",
              f"T_кал = {fmt(s3['T_kal'], 4)}", ""]
    rows = read_rows("s4_studies.csv")
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else float("nan")
    if rows:
        grp = {}
        for r in rows:
            key = ("ACDC" if r["dataset"] == "ACDC" else r["vendor"], r["part"])
            grp.setdefault(key, []).append(r)
        keys = sorted(grp)
        L += ["## Точность и соблюдение ограничений графа (контрольные части)", "",
              "| Данные | n | Вариант | Dice | Dice ЛЖ | Dice МЛЖ | Dice ПЖ | HD95 ЛЖ/МЛЖ/ПЖ, мм (медиана) | Ошибка объёма ЛЖ/МЛЖ/ПЖ (медиана) | Доля с нарушениями | Доля с лишними компонентами | Доля отказов инициализации |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in keys:
            if key[1] != "control":
                continue
            rr = grp[key]
            for v, nm in (("net", "сеть"), ("layer", "сеть + слой (5.20)"), ("netogr", "сеть + алгоритм 4.1"), ("hyb", "гибрид")):
                d = np.array([f(r, f"{v}_dice") for r in rr])
                hd = "/".join(fmt(np.nanmedian([f(r, f"{v}_hd95_{c}") for r in rr]), 1) for c in ("LV", "MYO", "RV"))
                ve = "/".join(fmt(np.nanmedian([f(r, f"{v}_vol_err_{c}") for r in rr]), 3) for c in ("LV", "MYO", "RV"))
                nv = np.mean([f(r, f"{v}_n_viol") > 0 for r in rr])
                ex = np.mean([any(f(r, f"{v}_ncc_{c}") > 1 for c in ("LV", "MYO", "RV")) for r in rr])
                L.append(f"| {key[0]} | {len(rr)} | {nm} | {fmt(np.nanmean(d))} ± {fmt(np.nanstd(d))} | "
                         + " | ".join(fmt(np.nanmean([f(r, f'{v}_dice_{c}') for r in rr])) for c in ("LV", "MYO", "RV"))
                         + f" | {hd} | {ve} | {fmt(nv)} | {fmt(ex)} | "
                         + (fmt(np.mean([f(r, f"{v}_init_ok") == 0 for r in rr])) if v in ("hyb", "netogr") else "–") + " |")
        L += ["", "## Неопределённость (раздел 5.4)", "",
              "| Данные | n | ECE до (ȳ) | ECE после (y_кал) | (5.28): лев./прав. (медиана), L_F априорн. | то же, L_F по ‖𝔐‖₂ | итераций слоя (ср./макс.) | N_уст/N_MC (ср.) | доля с N_уст = N_MC | нарушений утв. 5.8 | ρ_S(c_уст, 1 − Dice) | ρ_S(площадь 𝒱, 1 − Dice) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in keys:
            rr = [r for r in grp[key] if r.get("roi_empty") == "0"]
            if not rr:
                continue
            ece = {}
            for t in ("ybar", "ykal"):
                n = np.sum([json.loads(r[f"ece_{t}_n"]) for r in rr if r.get(f"ece_{t}_n")], 0)
                c = np.sum([json.loads(r[f"ece_{t}_c"]) for r in rr if r.get(f"ece_{t}_c")], 0)
                a = np.sum([json.loads(r[f"ece_{t}_a"]) for r in rr if r.get(f"ece_{t}_a")], 0)
                ece[t] = float(np.sum(np.abs(a - c)) / max(np.sum(n), 1))
            rat = [f(r, "lhs528") / f(r, "rhs528") for r in rr if f(r, "rhs528") > 0]
            rat2 = [f(r, "lhs528") / f(r, "rhs528_emp") for r in rr if f(r, "rhs528_emp") > 0]
            nu = [f(r, "N_ust") / f(r, "N_MC") for r in rr if r.get("N_ust")]
            full = [f(r, "N_ust") == f(r, "N_MC") for r in rr if r.get("N_ust")]
            v58 = int(np.nansum([f(r, "viol_5_8") for r in rr if r.get("viol_5_8")]))
            err = np.array([1 - f(r, "hyb_dice") for r in rr if r.get("N_ust")])
            cu = np.array([f(r, "c_ust") for r in rr if r.get("N_ust")])
            va = np.array([f(r, "V_area_mean") for r in rr if r.get("N_ust")])
            rs1 = spearmanr(cu, err).statistic if len(err) > 2 else float("nan")
            rs2 = spearmanr(va, err).statistic if len(err) > 2 else float("nan")
            L.append(f"| {key[0]} ({key[1]}) | {len(rr)} | {fmt(ece['ybar'], 4)} | {fmt(ece['ykal'], 4)} | {fmt(np.median(rat) if rat else float('nan'), 4)} | "
                     f"{fmt(np.median(rat2) if rat2 else float('nan'), 4)} | {fmt(np.mean([f(r, 'it_mean') for r in rr]), 1)}/{int(max(f(r, 'it_max') for r in rr))} | "
                     f"{fmt(np.mean(nu) if nu else float('nan'))} | {fmt(np.mean(full) if full else float('nan'))} | {v58} | {fmt(rs1)} | {fmt(rs2)} |")
        L += ["", "Покрытие 95 %-ных интервалов объёма (замечание 5.1): доля исследований, где |V(u) − V^эт| ≤ 1,96 σ", "",
              "| Данные | Класс | только σ^анс (5.31) | только σ поля (3.27) | σ_V (замечание 5.1) | σ^анс, мл (медиана) | σ поля, мл (медиана) |",
              "|---|---|---|---|---|---|---|"]
        for key in keys:
            rr = [r for r in grp[key] if r.get("cov_tot_LV") not in (None, "")]
            if not rr:
                continue
            for c, nm in (("LV", "ЛЖ"), ("MYO", "МЛЖ"), ("RV", "ПЖ")):
                L.append(f"| {key[0]} ({key[1]}) | {nm} | {fmt(np.mean([f(r, f'cov_ens_{c}') for r in rr]))} | {fmt(np.mean([f(r, f'cov_fld_{c}') for r in rr]))} | "
                         f"{fmt(np.mean([f(r, f'cov_tot_{c}') for r in rr]))} | {fmt(np.median([f(r, f'sV_ens_{c}') for r in rr]), 2)} | {fmt(np.median([f(r, f'sV_fld_{c}') for r in rr]), 2)} |")
    s5 = [jload(n) for n in sorted(os.listdir(OUT)) if n.startswith("s5_")]
    s5 = [s for s in s5 if s]
    if s5:
        L += ["", "## Самокалибровка гибридной модели по производителям M&Ms-1 (контрольная часть)", "",
              "| Производитель | n | Вариант | Dice (среднее ± СКО) | Dice ЛЖ | Dice МЛЖ | Dice ПЖ | HD95 ЛЖ, мм (медиана) | Доля с нарушениями |",
              "|---|---|---|---|---|---|---|---|---|"]
        tests = []
        for s in s5:
            by = {}
            for r in s["rows"]:
                by.setdefault(r["variant"], []).append(r)
            for tag in ("без изменений", "самокалибровка", "оракул"):
                rr = by.get(tag, [])
                if not rr:
                    continue
                d = np.array([r["dice"] for r in rr])
                L.append(f"| {s['vendor']} | {len(rr)} | {tag} | {fmt(np.nanmean(d))} ± {fmt(np.nanstd(d))} | "
                         + " | ".join(fmt(np.nanmean([r[f'dice_{c}'] for r in rr])) for c in ("LV", "MYO", "RV"))
                         + f" | {fmt(np.nanmedian([r['hd95_LV'] for r in rr]), 2)} | {fmt(np.mean([r['n_viol'] > 0 for r in rr]))} |")
            a = np.array([r["dice"] for r in sorted(by.get("без изменений", []), key=lambda r: r["id"])])
            b = np.array([r["dice"] for r in sorted(by.get("самокалибровка", []), key=lambda r: r["id"])])
            c = np.array([r["dice"] for r in sorted(by.get("оракул", []), key=lambda r: r["id"])])

            def wp(x, y):
                try:
                    return float(wilcoxon(x, y, zero_method="zsplit").pvalue) if len(x) > 1 and np.any(x != y) else float("nan")
                except Exception:
                    return float("nan")
            if len(a) == len(b) == len(c) and len(a):
                gap = (np.nanmean(b) - np.nanmean(a)) / (np.nanmean(c) - np.nanmean(a)) if np.nanmean(c) != np.nanmean(a) else float("nan")
                tests.append((s["vendor"], np.nanmedian(b - a), wp(b, a), np.nanmedian(c - b), wp(c, b), gap))
        L += ["", "| Производитель | медиана (самокалибровка − без изменений) | p | медиана (оракул − самокалибровка) | p | доля разрыва |",
              "|---|---|---|---|---|---|"]
        for t in tests:
            L.append(f"| {t[0]} | {fmt(t[1])} | {fmt(t[2], 4)} | {fmt(t[3])} | {fmt(t[4], 4)} | {fmt(t[5])} |")
        L += ["", "Параметры и τ_К (5.9) между −J и средним Dice на точках Π_Θ:", "",
              "| Производитель | Θ_д самокалибровки | Θ_д оракула | " + " | ".join(K10.CRIT) + " | J (5.8) | время самокалибровки, мин |",
              "|---|---|---|" + "---|" * (len(K10.CRIT) + 2)]
        for s in s5:
            L.append(f"| {s['vendor']} | {', '.join(f'{v:.3g}' for v in s['theta_sc'])} | {', '.join(f'{v:.3g}' for v in s['theta_or'])} | "
                     + " | ".join(fmt(s["tau_m"][c]) for c in K10.CRIT) + f" | {fmt(s['tau_J'])} | {fmt(s['time_sc_s'] / 60, 1)} |")
    s6 = jload("s6_failure.json")
    if s6:
        L += ["", "## Обнаружение отказов (раздел 5.5), входная разметка - ансамбль сетей", "",
              f"Исследований: калибровочная выборка {s6['n_cal']} (доля отказов {fmt(s6['fail_rate_cal'])}), "
              f"контрольная {s6['n_ctl']} (доля отказов {fmt(s6['fail_rate_ctl'])}); пороги {cfg['thr']}, S_ч^цел = {cfg['S_target']}", "",
              "| Индекс | AUC [95 % ДИ] | AP | Чувствительность | Специфичность | Доля проверяемых | AUC только для количественных отказов |",
              "|---|---|---|---|---|---|---|"]
        for nm in ("полный", "операторно-графовые", "только U, H, c_V"):
            r = s6.get(nm, {})
            if "auc" not in r:
                continue
            ci = f"[{fmt(r['auc_ci'][0])}; {fmt(r['auc_ci'][1])}]" if r.get("auc_ci") else ""
            L.append(f"| {nm} | {fmt(r['auc'])} {ci} | {fmt(r['ap'])} | {fmt(r['sens'])} | {fmt(r['spec'])} | {fmt(r['share_checked'])} | {fmt(r['auc_quant_only'])} |")
        r = s6.get("полный", {})
        if "w" in r:
            L += ["", "Веса полного индекса (стандартизованные признаки): " + ", ".join(f"{k} {v:.3f}" for k, v in r["w"].items())]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fo:
        fo.write("\n".join(L) + "\n")


# ------------------------------------------------------------------ главная функция

def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--acdc", default=DEF_ACDC)
    ap.add_argument("--mms", default=DEF_MMS)
    ap.add_argument("--out", default=os.path.join(HERE, "results11"))
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--stop-after", default="", help="S1, S2, ... - остановиться после этапа")
    ap.add_argument("--epochs", type=int, default=0, help="число эпох обучения (по умолчанию 30, в --quick 6)")
    a = ap.parse_args()
    cfg = json.loads(json.dumps(QUICK if a.quick else FULL))
    if a.epochs:
        cfg["net"]["epochs"] = a.epochs
    OUT = a.out
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    acdc = Dd.acdc_cases(a.acdc)
    mms = Dd.mms_cases(a.mms)
    vendors = sorted({c["vendor"] for c in mms})
    info = {"acdc_frames": len(acdc), "acdc_patients": len({c["patient"] for c in acdc}), "mms_frames": len(mms),
            "mms_vendors": {v: sum(c["vendor"] == v for c in mms) for v in vendors}}
    log(f"Найдено: {json.dumps(info, ensure_ascii=False)}")
    if a.describe:
        return
    if not acdc:
        sys.exit(f"ACDC не найден в {a.acdc}")
    # разбиение: ACDC 001-100 - обучение сетей; 101-150 - калибровочная и контрольная выборки (по пациентам)
    pats = sorted({c["patient"] for c in acdc}, key=pnum)
    tr_p = [p for p in pats if pnum(p) <= 100][: cfg["acdc_train_max"]]
    rest_p = [p for p in pats if pnum(p) > 100]
    if not rest_p:
        k = int(len(pats) * 2 / 3); tr_p, rest_p = pats[:k][: cfg["acdc_train_max"]], pats[k:]
    rng = np.random.default_rng([cfg["seed"], 1])
    rest_p = [rest_p[i] for i in rng.permutation(len(rest_p))]
    if a.quick:
        rest_p = rest_p[: 2 * cfg["n_acdc_calib"]]
    cal_p = set(rest_p[: cfg["n_acdc_calib"]]); ctl_p = set(rest_p[cfg["n_acdc_calib"]:])
    train_cases = [c for c in acdc if c["patient"] in tr_p]
    acdc_cal = [c for c in acdc if c["patient"] in cal_p]; acdc_ctl = [c for c in acdc if c["patient"] in ctl_p]
    groups = {("ACDC", "calib"): acdc_cal, ("ACDC", "control"): acdc_ctl}
    vsplit = {}
    for v in vendors:
        cs = [c for c in mms if c["vendor"] == v]
        if cfg["mms_max_pat"]:
            keep = sorted({c["patient"] for c in cs})[: cfg["mms_max_pat"]]
            cs = [c for c in cs if c["patient"] in keep]
        ca, ct = Dd.split_patients(cs, 0.5, cfg["seed"], v)
        vsplit[v] = (ca, ct)
        groups[(v, "calib")] = ca
        groups[(v, "control")] = ct
    log(f"ACDC: обучение {len(train_cases)} кадров, калибровочная {len(acdc_cal)}, контрольная {len(acdc_ctl)}; "
        + "; ".join(f"{v}: {len(vsplit[v][0])}/{len(vsplit[v][1])}" for v in vendors))
    jdump({"cfg": cfg, "info": info, "train_patients": tr_p, "acdc_calib": sorted(cal_p), "acdc_control": sorted(ctl_p),
           "mms_split": {v: [sorted({c['patient'] for c in vsplit[v][0]}), sorted({c['patient'] for c in vsplit[v][1]})] for v in vendors}},
          "setup.json")
    import torch
    import net11
    dev = net11.device_auto(a.device)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - a.workers))
    t0 = time.time()
    nets = stage_train(cfg, train_cases, dev)
    if a.stop_after == "S1":
        return
    # референсные объёмы (c_V) по разметке обучающей выборки ACDC
    rv = jload("ref_vol.json")
    if not rv:
        vols = {c: [] for c in ("LV", "MYO", "RV")}
        for cs in train_cases:
            V = Dd.load(cs)
            if V is None:
                continue
            for k, c in ((1, "LV"), (2, "MYO"), (3, "RV")):
                vols[c].append(Dd.volume_ml(V["gt"], k, V["spacing"]))
        rv = {c: [float(np.mean(x)), float(np.std(x) + 1e-6)] for c, x in vols.items()}
        jdump(rv, "ref_vol.json")
    log("Загрузка калибровочной выборки ACDC")
    Vcal = load_cases(acdc_cal, "кадров")
    stage_layer(cfg, nets, dev, Vcal)
    if a.stop_after == "S2":
        return
    Hb.warmup()
    lam = cfg["net"]["lam_layer"]
    model = Model(nets, dev, cfg["net"], lam)
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        src = stage_source(cfg, model, pool, a.workers, Vcal)
        model.Tkal = src["T_kal"]
        summary(cfg, info)
        if a.stop_after == "S3":
            return
        stage_studies(cfg, model, pool, a.workers, groups, src, rv)
        stage_failure(cfg)
        summary(cfg, info)
        if a.stop_after == "S4":
            return
        for v in vendors:
            stage_selfcal(cfg, model, pool, a.workers, v, vsplit[v][0], vsplit[v][1], src)
            summary(cfg, info)
    stage_failure(cfg)
    summary(cfg, info)
    env = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "torch": torch.__version__,
           "device": str(dev), "workers": a.workers, "time_total_s": time.time() - t0}
    jdump(env, "environment.json")
    log(f"Готово за {(time.time() - t0) / 3600:.2f} ч; результаты - {OUT}")


if __name__ == "__main__":
    main()
