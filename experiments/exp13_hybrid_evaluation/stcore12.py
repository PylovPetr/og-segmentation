"""Дискретная часть эксперимента раздела 3.6 (выполняется в рабочих процессах, без PyTorch).

Одно многофазное исследование: пофазная модель (вариант Б, (3.6) при λ_вр = 0, утверждение 3.1) и
пространственно-временная модель (вариант А, функционал (3.5)) для одного или нескольких λ_вр.

Метод для варианта А - блочный покоординатный спуск по фазам: при фиксированных метках остальных фаз
временная составляющая (3.11) для вершин фазы s - унарное слагаемое, и задача по u^[s] - задача (2.43)
со стоимостью D^[s] + λ_вр T^[s]; она решается алгоритмом 4.1 из текущего приближения. Каждый блок не
увеличивает E_пв, поэтому E_пв монотонно не возрастает (проверяется и записывается). Мягкие меры (3.17), (3.18)
в минимизируемый функционал не включены (λ_r = 0) и только измеряются; временной запрет пары ЛЖ - ПЖ (3.16)
задан мягко элементом A^вр.
"""
import math
import time
import traceback

import numpy as np
from scipy import ndimage as ndi

import calib10 as K10
import data8 as d8
import exp8 as X8
import hyb11 as Hb
import ogr10 as O
import og8_core as C

LV, MYO, RV = 1, 2, 3
KC = 4
ST26 = np.ones((3, 3, 3), bool)
SETS = (("LV", (LV,)), ("MYO", (MYO,)), ("RV", (RV,)), ("LV+MYO", (LV, MYO)))   # M_k и накопленная M_k+
DESC = ("cc", "cav", "tun")


# ------------------------------------------------------------------ граф фаз, временные веса

def phase_edges(S, closed):
    """(3.7): путь или цикл."""
    e = [(s, s + 1) for s in range(S - 1)]
    if closed and S >= 3:
        e.append((S - 1, 0))
    return e


def _grad(I):
    gx, gy = np.gradient(I, axis=(0, 1))
    return np.hypot(gx, gy)


def _gauss(x2, sigma):
    return 1.0 if math.isinf(sigma) else np.exp(-x2 / (2.0 * sigma ** 2))


def temporal_weights(In, P, s, t, cfg, sigma_P, dphi):
    """ω^{ss',k} (3.9), (3.10): (K, X, Y, Z). Множитель U - в той же форме, что в пространственных весах
    программы (data8.weights)."""
    wb = _gauss(dphi ** 2, cfg["sigma_phi"]) * _gauss((In[..., s] - In[..., t]) ** 2, cfg["sigma_I_t"])
    if not math.isinf(cfg["sigma_g_t"]):
        g = 0.5 * (_grad(In[..., s]) + _grad(In[..., t]))
        wb = wb * _gauss(g ** 2, cfg["sigma_g_t"])
    Ps, Pt = P[..., s], P[..., t]
    Ub = 0.5 * ((1.0 - Ps.max(0)) + (1.0 - Pt.max(0)))
    fu = (1.0 + cfg["mu_U"] * Ub) / (1.0 + cfg["mu_U"])
    sP = cfg.get("sigma_P_t", sigma_P)
    if math.isinf(sP):
        return np.broadcast_to((wb * fu)[None], Ps.shape).copy()
    return (wb * fu)[None] * np.exp(-(Ps - Pt) ** 2 / (2.0 * sP ** 2))


def graph_t(g):
    """Граф варианта А: граф фазы и сохранение топологии (простая точка) масок ЛЖ, миокарда ЛЖ, ПЖ и ЛЖ ∪ миокард:
    временная составляющая не создаёт и не устраняет компонент, полостей и туннелей разметки фазы."""
    masks = []
    for _, ks in SETS:
        m = np.zeros(KC, bool)
        m[list(ks)] = True
        masks.append(m)
    gt = C.Graph(g.K, g.A, g.F, g.rel, adj_pairs=[tuple(x) for x in g.adj_pairs], wcon=g.wcon, lam_con=g.lam_con,
                 topo=np.array(masks))
    gt.kind, gt.slice_axis = getattr(g, "kind", "heart"), getattr(g, "slice_axis", 2)
    return gt


def A_t(cfg):
    A = np.ones((KC, KC)) - np.eye(KC)
    A[LV, RV] = A[RV, LV] = cfg["a_forb_t"]
    return A


def t_unary(a_mat, w, ub):
    """Унарное слагаемое (3.11) для меток a при метке ub соседней фазы: A_ab (ω^a + ω^b) / 2, (K, ...)."""
    wb = np.take_along_axis(w, ub[None], 0)[0]
    return a_mat[:, ub] * 0.5 * (w + wb[None])


def e_t(a_mat, w, ua, ub):
    wa = np.take_along_axis(w, ua[None], 0)[0]
    wb = np.take_along_axis(w, ub[None], 0)[0]
    return float((a_mat[ua, ub] * 0.5 * (wa + wb)).sum())


# ------------------------------------------------------------------ дескрипторы топологии (3.15)

def euler(X):
    """Эйлерова характеристика объединения замкнутых кубов-вокселей (26-связность переднего плана)."""
    X = np.pad(X, 1)
    C = int(X.sum())
    F = int((X[1:] | X[:-1]).sum() + (X[:, 1:] | X[:, :-1]).sum() + (X[:, :, 1:] | X[:, :, :-1]).sum())
    Ez = int((X[1:, 1:] | X[:-1, 1:] | X[1:, :-1] | X[:-1, :-1]).sum())
    Ex = int((X[:, 1:, 1:] | X[:, :-1, 1:] | X[:, 1:, :-1] | X[:, :-1, :-1]).sum())
    Ey = int((X[1:, :, 1:] | X[:-1, :, 1:] | X[1:, :, :-1] | X[:-1, :, :-1]).sum())
    a, b = X[1:], X[:-1]
    Y = a | b
    Y = Y[:, 1:] | Y[:, :-1]
    Y = Y[:, :, 1:] | Y[:, :, :-1]
    V = int(Y.sum())
    return V - (Ex + Ey + Ez) + F - C


def descriptors(u):
    """Для каждого множества SETS: число 26-компонент, полостей (6-компонент дополнения, не касающихся границы),
    туннелей (b1 = b0 + b2 - χ)."""
    out = []
    for _, ks in SETS:
        X = np.isin(u, ks)
        if not X.any():
            out += [0, 0, 0]
            continue
        b0 = int(ndi.label(X, ST26)[1])
        b2 = int(ndi.label(np.pad(~X, 1, constant_values=True))[1]) - 1
        out += [b0, b2, b0 + b2 - euler(X)]
    return out


def forb_pairs(ua, ub):
    return int((((ua == LV) & (ub == RV)) | ((ua == RV) & (ub == LV))).sum())


# ------------------------------------------------------------------ результаты варианта

def summarize(labels, refs, sp, edges):
    """labels - функция s -> полная разметка фазы."""
    vols, topo = [], []
    for s in range(refs["S"]):
        u = labels(s)
        vols.append([int((u == k).sum()) for k in (LV, MYO, RV)])
        topo.append(descriptors(u))
    forb = [forb_pairs(labels(a), labels(b)) for a, b in edges]
    q = {}
    for tag, t, gt in refs["frames"]:
        q[tag] = K10.quality(labels(t), {"gt": gt, "spacing": sp})
    return {"n": np.array(vols).T.tolist(), "topo": topo, "forb": forb, "q": q}


def embed(u_roi, roi, shape):
    u = np.zeros(shape, np.uint8)
    u[roi] = u_roi
    return u


# ------------------------------------------------------------------ задание: одно исследование

def task_study(d):
    try:
        return _task_study(d)
    except Exception:
        return {"id": d.get("id"), "error": traceback.format_exc()}


def _task_study(d):
    t0 = time.time()
    cfg = d["cfg"]
    sp = tuple(d["spacing"])
    In, P = d["In"].astype(np.float64), d["P"].astype(np.float64)     # (X, Y, Z, S), (K, X, Y, Z, S)
    S = In.shape[-1]
    roi, shape = d["roi"], d["shape"]
    sig_I, sig_P, lam = d["theta"]
    edges = phase_edges(S, cfg["closed"])
    refs = {"S": S, "frames": d["frames"]}
    out = {k: d[k] for k in ("id", "dataset", "vendor", "group", "patient")}
    out.update({"S": S, "edges": edges, "spacing": list(sp), "n_roi": int(In[..., 0].size), "ref": d["ref"],
                "ref_meta": d["ref_meta"], "vox_ml": sp[0] * sp[1] * sp[2] / 1000.0})
    out["gt_n"] = {tag: [int((gt == k).sum()) for k in (LV, MYO, RV)] for tag, _, gt in d["frames"]}
    # вариант Н: ансамбль сетей (argmax P̄) - справочный
    out["N"] = summarize(lambda s: d["u_net"][..., s], refs, sp, edges)
    # вариант Б: алгоритм 4.1 в каждой фазе
    g = O.graph(sp)
    D, fixed, uB, EB = [None] * S, [None] * S, [None] * S, [None] * S
    t1 = time.time()
    bad = []
    for s in range(S):
        Ds, Ws = Hb.rep(In[..., s], P[..., s], sp, sig_I, sig_P)
        D[s] = Ds
        u, E, ok, fx = O.solve(Ds, Ws, P[..., s], g, lam)
        if u is None:
            bad.append(s)
            continue
        fixed[s], uB[s], EB[s] = fx, u, E
    # фазы без начального приближения подраздела 4.1.2: старт из решения ближайшей фазы - при общей Ω_ROI
    # класс L_A один для всех фаз (лемма 3.1), поэтому эта разметка допустима (ср. теорему 3.2)
    out["init_from_neighbor"] = len(bad)
    if len(bad) == S:
        out["fail"] = "нет начального приближения ни в одной фазе"
        return out
    for s in bad:
        src = min((t for t in range(S) if uB[t] is not None and t not in bad), key=lambda t: min(abs(t - s), S - abs(t - s)))
        Ws = d8.weights(In[..., s], P[..., s], sp, sig_I, sigma_P=sig_P, mu_U=Hb.MU_U)
        if not X8.in_LA(uB[src], g, D[s], Ws, lam)[0]:
            out["fail"] = f"нет допустимого начального приближения в фазе {s}"
            return out
        u, E, ok, fx = O.solve(D[s], Ws, P[..., s], g, lam, u0=uB[src])
        fixed[s], uB[s], EB[s] = fx, u, E
    out["B"] = summarize(lambda s: embed(uB[s], roi, shape), refs, sp, edges)
    out["B"]["E_og"] = float(sum(EB))
    out["B"]["time"] = time.time() - t1
    # временные веса и матрица A^вр
    a_mat = A_t(cfg)
    dphi = 100.0 / S
    w = {e: temporal_weights(In, P, e[0], e[1], cfg, sig_P, dphi) for e in edges}
    nb = {s: [] for s in range(S)}
    for e in edges:
        nb[e[0]].append((e[1], w[e])); nb[e[1]].append((e[0], w[e]))
    out["E_t_B"] = float(sum(e_t(a_mat, w[e], uB[e[0]], uB[e[1]]) for e in edges))
    # вариант А для каждого λ_вр
    gA = graph_t(g) if cfg.get("topo_t", True) else g
    for lt in d["lam_t"]:
        t1 = time.time()
        u = [x.copy() for x in uB]
        Eog = list(EB)
        hist = [float(sum(Eog) + lt * out["E_t_B"])]
        mono, sweeps, nch_tot, st_bad = True, 0, 0, 0
        for sw in range(cfg["max_sweeps"]):
            nch = 0
            for s in range(S):
                T = np.zeros_like(D[s])
                for t, ws in nb[s]:
                    T += t_unary(a_mat, ws, u[t])
                Dp = D[s] + lt * T
                Ws = d8.weights(In[..., s], P[..., s], sp, sig_I, sigma_P=sig_P, mu_U=Hb.MU_U)
                un, info = X8.run_ogr(u[s], gA, Dp, Ws, P[..., s], O.CFG, lam, fixed=fixed[s])
                if info["stop"] != "стационарность":
                    st_bad += 1
                c = int((un != u[s]).sum())
                nch += c
                u[s] = un
                Eog[s] = X8.energy(un, g, D[s], Ws, lam)[0]
            sweeps = sw + 1
            nch_tot += nch
            Et = sum(e_t(a_mat, w[e], u[e[0]], u[e[1]]) for e in edges)
            hist.append(float(sum(Eog) + lt * Et))
            if hist[-1] > hist[-2] + 1e-9 * max(1.0, abs(hist[-2])):
                mono = False
            if nch == 0:
                break
        key = f"A{lt:g}"
        out[key] = summarize(lambda s: embed(u[s], roi, shape), refs, sp, edges)
        out[key].update({"lam_t": lt, "sweeps": sweeps, "changes": nch_tot, "E_hist": hist, "monotone": mono,
                         "E_og": float(sum(Eog)), "E_t": float(Et), "nonstat": st_bad,
                         "changed_vox_frac": float(sum(int((u[s] != uB[s]).sum()) for s in range(S))) / (S * u[0].size),
                         "time": time.time() - t1})
    out["time"] = time.time() - t0
    return out


def warmup():
    Hb.warmup()
