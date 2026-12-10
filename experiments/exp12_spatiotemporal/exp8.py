"""Эксперимент статьи 8 для одного исследования.

Э1 (K = 4, ACDC; фантомы): метод ОГР (алгоритм 4.1), двойственная нижняя граница (4.25) подъёмом (4.27),
    зазор (4.28), разложение (4.32), декодированная разметка (4.30) и условие утверждения 4.3,
    оценки теоремы 4.6 и следствия 4.1, двойственно-направленное уточнение (алгоритм 4.2).
Э2 (K = 2, ACDC; ЛЖ / остальное, модель Поттса без ограничений): нижняя граница против точного минимума
    (лемма 4.4, в)), метод и уточнение против точного минимума.
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata

import og8_core as C
import data8 as dio

ST26 = np.ones((3, 3, 3), bool)

CFG = {
    "eps": 1e-3, "lam_gr": 0.5, "lam_con": 1.0, "sigma_P": 0.3, "mu_U": 1.0,
    "theta0": 0.025, "thetaU": 0.075, "thetaq": 0.05, "tauP": 0.9, "tauU": 0.1, "tauR": 0.1,
    "Nmax": 100, "deltaE": 1e-5, "deltaL": 5e-4,
    "lb_sweeps": 2000, "lb_tol": 1e-9,
    "g_dop": 0.0,          # порог шага 2 алгоритма 4.2; 0 - уточнение выполняется всегда (для измерения эффекта)
}


# ------------------------------------------------------------------ функционал и класс L_A

def ncc_all(u, K):
    return np.array([ndi.label(u == k, ST26)[1] for k in range(K)], dtype=np.int64)


def e_con(u, g):
    if g.lam_con <= 0:
        return 0.0
    n = ncc_all(u, g.K)
    return float(g.lam_con * sum(g.wcon[k] * max(0, n[k] - 1) for k in range(g.K)))


def energy(u, g, D, W, lam):
    """E_OG(u) (2.42), попарная часть E_пар(u) (4.20) и признак отсутствия запрещённых пар."""
    ep, ok = C.pair_energy(u, D, W, C.OFFS, lam, g.A, g.F, g.rel, g.ordflag)
    return ep + e_con(u, g), ep, ok


def _ncav(X):
    """Число полостей: 6-компоненты дополнения, не касающиеся границы области (метки вне области - фон)."""
    lab, nb = ndi.label(np.pad(~X, 1, constant_values=True))
    return nb - 1


def topo_ok(u, g):
    """Топологические ограничения фантомов: каждое множество topo - одна 26-компонента;
    накопленные области (более одного класса) - без полостей."""
    for m in g.topo:
        X = m[u]
        if ndi.label(X, ST26)[1] != 1:
            return False
        if m.sum() > 1 and _ncav(X) != 0:
            return False
    if g.kind == "shells":
        # самая внутренняя маска - без полостей
        if _ncav(u == g.K - 1) != 0:
            return False
    return True


def in_LA(u, g, D, W, lam):
    """Принадлежность классу L_A: запрещённые пары и порядок, обязательная смежность, топология, наличие слоёв."""
    _, _, ok = energy(u, g, D, W, lam)
    if not ok:
        return False, "пары"
    if g.adj_pairs.size:
        gam = C.adj_counts(u, C.OFFS, g.adjoff, g.K)
        for a, b in g.adj_pairs:
            if gam[a, b] < 1:
                return False, "смежность"
    if g.topo.shape[0] and not topo_ok(u, g):
        return False, "топология"
    if g.presence:
        for k in range(g.K):
            if not (u == k).any(axis=0).all():
                return False, "наличие слоёв"
    return True, ""


# ------------------------------------------------------------------ алгоритм 4.1

def _neighbor_diff(u):
    """Доля 26-соседей с другой меткой (множитель в (4.5)); граница области - вне соседей."""
    n = u.shape
    diff = np.zeros(n); cnt = np.zeros(n)
    for s in C.OFFS:
        si, sj = dio._pair_slices(n, s)
        diff[si] += (u[si] != u[sj]); cnt[si] += 1
    return diff / np.maximum(cnt, 1), diff > 0


def run_ogr(u0, g, D, W, P, cfg, lam, fixed=None):
    """Алгоритм 4.1 из u0 ∈ L_A. Возвращает разметку и сведения о запуске."""
    t0 = time.time()
    K = g.K
    n = u0.shape
    u = u0.astype(np.int64).copy()
    U = 1.0 - P.max(0)
    sp = np.sort(P, 0)
    q = sp[-1] - sp[-2]
    theta = cfg["theta0"] + cfg["thetaU"] * (1.0 - U) + cfg["thetaq"] * q          # (4.9)
    if fixed is None:                                                                # (4.2)
        fixed = np.zeros(n, bool)
        for k in range(K):
            fixed |= (u0 == k) & (P[k] >= cfg["tauP"]) & (U <= cfg["tauU"])
    rel_mask = ~fixed
    ncc = ncc_all(u, K)
    gam = C.adj_counts(u, C.OFFS, g.adjoff, K)
    cnt = np.zeros((n[1], n[2], K), np.int64)
    if g.presence:
        for k in range(K):
            cnt[:, :, k] = (u == k).sum(0)
    N = u.size
    stamp = np.zeros(1, np.int64); mark = np.zeros(N, np.int64)
    owner = np.zeros(N, np.int64); queue = np.zeros(N, np.int64)
    E, _, _ = energy(u, g, D, W, lam)
    E0 = E
    info = {"passes": 0, "changes": 0, "bfs": 0, "stop": "", "dE_err": 0.0, "ncc_mismatch": 0,
            "monotone": True}
    control = False
    lin = np.arange(N).reshape(n)
    for t in range(cfg["Nmax"]):
        fr, boundary = _neighbor_diff(u)
        pi = U * (1.0 - q) * (1.0 + fr)                                             # (4.5)
        act = rel_mask if control else (rel_mask & ((pi >= cfg["tauR"]) | boundary))   # (4.6)
        idx = lin[act]
        order = idx[np.lexsort((idx, -pi[act]))].astype(np.int64)
        stats = np.zeros(3)
        C.ogr_pass(u, order, D, W, C.OFFS, lam, g.A, g.F, g.rel, g.adjoff, g.adjreq, g.wcon, g.lam_con,
                   ncc, gam, g.ordflag, g.presence, cnt, g.topo, theta, C.POS, C.ADJ26, C.ADJ6, C.IN18,
                   C.FACE, stamp, mark, owner, queue, stats)
        nch = int(stats[0])
        info["passes"] = t + 1
        info["changes"] += nch
        info["bfs"] += int(stats[1])
        Enew, _, _ = energy(u, g, D, W, lam)
        info["dE_err"] = max(info["dE_err"], abs(E + stats[2] - Enew))
        if Enew > E + 1e-9 * max(1.0, abs(E)):
            info["monotone"] = False
        nre = ncc_all(u, K)
        tracked = g.wcon > 0
        if not np.array_equal(ncc[tracked], nre[tracked]):
            info["ncc_mismatch"] += 1
        ncc = nre
        dEt = (E - Enew) / (abs(E) + cfg["eps"])                                       # (4.11)
        dLt = nch / N
        E = Enew
        if control and nch == 0:
            info["stop"] = "стационарность"
            break
        control = (not control) and (nch == 0 or (dEt <= cfg["deltaE"] and dLt <= cfg["deltaL"]))
        if t + 1 == cfg["Nmax"]:
            info["stop"] = "предел проходов"
    info["E0"] = E0
    info["E"] = E
    info["time"] = time.time() - t0
    return u, info


# ------------------------------------------------------------------ двойственная граница

def lower_bound(g, D, W, lam, cfg):
    t0 = time.time()
    K = g.K
    n = D.shape[1:]
    ei, ej, we, er, eo = dio.edge_lists(W, n, g.rel, g.ordflag)
    th = np.ascontiguousarray(D.reshape(K, -1).T.copy())
    dl = np.zeros((ei.size, 2, K))
    hist = np.zeros(cfg["lb_sweeps"])
    Fi = np.where(g.F, np.inf, 0.0)
    nsw = C.dual_ascent(th, ei, ej, we, er, eo, lam, g.A, Fi, dl, cfg["lb_sweeps"], cfg["lb_tol"], hist)
    return {"th": th, "dl": dl, "edges": (ei, ej, we, er, eo), "sweeps": int(nsw),
            "hist": hist[:nsw], "time": time.time() - t0}


def gap_info(u, E_og, lbres, g, lam, Estar):
    ei, ej, we, er, eo = lbres["edges"]
    th, dl = lbres["th"], lbres["dl"]
    ul = u.ravel().astype(np.int64)
    lb, sgi, sge, gmap = C.dual_value_gap(th, ei, ej, we, er, eo, lam, g.A, g.F, dl, ul)
    gap = E_og - lb
    return {"LB": lb, "gap": gap, "g_rel": gap / (E_og - Estar) if E_og > Estar else float("nan"),
            "sum_Gi": sgi, "sum_Gij": sge, "map": gmap}


def budget(u, gap, th, spacing, K):
    """Теорема 4.6, в) и следствие 4.1: n^д, n̄(g), граница числа различающихся вокселей и объёма (мл)."""
    srt = np.sort(th, 1)
    mhat = np.sort(srt[:, 1] - srt[:, 0])
    nbar = int(np.searchsorted(np.cumsum(mhat), gap, side="right"))
    ud = th.argmin(1)
    nd = int((u.ravel() != ud).sum())
    dv = float(np.prod(spacing)) / 1000.0
    return {"n_d": nd, "n_bar": nbar, "dist_frac": (nd + nbar) / u.size, "vol_bound_ml": dv * (nd + nbar)}


def auc(score, lab):
    lab = np.asarray(lab, bool)
    n1, n0 = int(lab.sum()), int((~lab).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def dice_mean(u, gt, K):
    ds = []
    for k in range(1, K):
        a, b = u == k, gt == k
        s = a.sum() + b.sum()
        if s:
            ds.append(2.0 * (a & b).sum() / s)
    return float(np.mean(ds)) if ds else float("nan")


# ------------------------------------------------------------------ Э1

def exp1(case, cfg=CFG):
    t0 = time.time()
    lam = cfg["lam_gr"]
    if case["dataset"] == "ACDC":
        V = dio.load_acdc(case)
        if V is None:
            return None
        I, gt, spacing = V["I"], V["gt"], V["spacing"]
        K = 4
        P = dio.hist_field(I, gt, K)
        g = dio.heart_graph(spacing, cfg["lam_con"])
        obj = "heart"
    else:
        gt, K, mu = dio.phantom(case["object"])
        spacing = case["spacing"]
        I, P = dio.phantom_field(gt, K, mu, case["noise"])
        g = dio.graph_for(case["object"], spacing, cfg["lam_con"])
        obj = case["object"]
    D = -np.log(P + cfg["eps"])
    sI = dio.sigma_I_estimate(I)
    W = dio.weights(I, P, spacing, sI, sigma_P=cfg["sigma_P"], mu_U=cfg["mu_U"])
    Estar = float(D.min(0).sum())                                                      # (4.12)
    row = {"dataset": case["dataset"], "case": case["id"], "object": obj, "K": K, "N_ROI": int(gt.size),
           "d1": spacing[0], "d2": spacing[1], "d3": spacing[2],
           "S_rel": int(g.rel.sum()), "E_star": Estar}
    u0 = dio.restore(D, g)
    ok0, why0 = (False, "отказ построения") if u0 is None else in_LA(u0, g, D, W, lam)
    row["init_ok"] = bool(ok0)
    row["init_reason"] = why0
    if not ok0:
        row["time"] = time.time() - t0
        return row
    # алгоритм 4.1
    u1, inf1 = run_ogr(u0, g, D, W, P, cfg, lam)
    E1, Ep1, ok1 = energy(u1, g, D, W, lam)
    row.update({"ogr_passes": inf1["passes"], "ogr_changes": inf1["changes"], "ogr_stop": inf1["stop"],
                "ogr_dE_err": inf1["dE_err"], "ogr_monotone": inf1["monotone"],
                "ogr_ncc_mismatch": inf1["ncc_mismatch"], "ogr_bfs": inf1["bfs"], "ogr_time": inf1["time"],
                "ogr_in_LA": in_LA(u1, g, D, W, lam)[0], "E_ogr": E1, "Enp_ogr": E1 - Ep1})
    # нижняя граница
    lbr = lower_bound(g, D, W, lam, cfg)
    gi1 = gap_info(u1, E1, lbr, g, lam, Estar)
    row.update({"LB": gi1["LB"], "lb_sweeps": lbr["sweeps"], "lb_time": lbr["time"],
                "lb_monotone": bool(np.all(np.diff(lbr["hist"]) >= -1e-9 * max(1.0, abs(gi1["LB"])))),
                "LB_ge_Estar": bool(gi1["LB"] >= Estar - 1e-9 * max(1.0, abs(Estar))),
                "gap_ogr": gi1["gap"], "g_rel_ogr": gi1["g_rel"],
                "identity_err": abs(gi1["sum_Gi"] + gi1["sum_Gij"] + (E1 - Ep1) - gi1["gap"]),
                "gap_share_Gi": gi1["sum_Gi"] / gi1["gap"] if gi1["gap"] > 0 else float("nan"),
                "gap_share_Enp": (E1 - Ep1) / gi1["gap"] if gi1["gap"] > 0 else float("nan")})
    gm = gi1["map"]
    gs = np.sort(gm)[::-1]
    c = np.cumsum(gs) / max(gs.sum(), 1e-300)
    row["vox90_frac"] = float((np.searchsorted(c, 0.9) + 1) / gm.size)
    err1 = (u1 != gt).ravel()
    row["auc_gapmap_err"] = auc(gm, err1)
    # декодированная разметка (4.30), утверждение 4.3
    th = lbr["th"]
    ei, ej, we, er, eo = lbr["edges"]
    ud = th.argmin(1).reshape(gt.shape).astype(np.int64)
    Ed, Epd, okd = energy(ud, g, D, W, lam)
    row["dec_pair_minus_LB"] = Epd - gi1["LB"]
    row["dec_pair_ok"] = bool(okd)
    row["dec_edges_disagree"] = int(C.edge_agreement(th, ei, ej, we, er, eo, lam, g.A, g.F, lbr["dl"],
                                                      ud.ravel(), 1e-9))
    inl, why = in_LA(ud, g, D, W, lam)
    row["dec_in_LA"] = bool(inl)
    row["dec_reason"] = why
    row["dec_Enp"] = Ed - Epd
    # алгоритм 4.2
    ub, ubest, Ebest = u1, "ogr", E1
    row["restart_done"] = False
    if gi1["g_rel"] > cfg["g_dop"]:
        if inl:
            v0, okv = ud, True                      # û^д ∈ L_A - запуск непосредственно из неё
            row["restart_from"] = "û^д"
        else:
            cost = th.T.reshape((K,) + gt.shape)
            v0 = dio.restore(cost, g)               # восстановление допустимости (подраздел 4.1.2) по D^
            okv = v0 is not None and in_LA(v0, g, D, W, lam)[0]
            row["restart_from"] = "восстановление"
        row["restart_init_ok"] = bool(okv)
        if okv:
            u2, inf2 = run_ogr(v0, g, D, W, P, cfg, lam)
            E2, _, _ = energy(u2, g, D, W, lam)
            row.update({"restart_done": True, "E_restart": E2, "restart_passes": inf2["passes"],
                        "restart_time": inf2["time"], "restart_in_LA": in_LA(u2, g, D, W, lam)[0]})
            if E2 < E1:
                ub, ubest, Ebest = u2, "restart", E2
    gib = gap_info(ub, Ebest, lbr, g, lam, Estar)
    row.update({"best": ubest, "E_best": Ebest, "gap_best": gib["gap"], "g_rel_best": gib["g_rel"],
                "improve_rel": (E1 - Ebest) / (E1 - Estar) if E1 > Estar else float("nan")})
    for tag, uu, gg in (("ogr", u1, gi1["gap"]), ("best", ub, gib["gap"])):
        b = budget(uu, gg, th, spacing, K)
        row.update({f"{k}_{tag}": v for k, v in b.items()})
    row["vol_lv_ml"] = float((ub == 1).sum() * np.prod(spacing) / 1000.0)
    row["dice_argmax"] = dice_mean(P.argmax(0), gt, K)
    row["dice_u0"] = dice_mean(u0, gt, K)
    row["dice_ogr"] = dice_mean(u1, gt, K)
    row["dice_best"] = dice_mean(ub, gt, K)
    row["err_ogr"] = float(err1.mean())
    row["err_best"] = float((ub != gt).mean())
    row["time"] = time.time() - t0
    return row


# ------------------------------------------------------------------ Э2 (K = 2, точный минимум)

def exp2(case, cfg=CFG):
    import maxflow
    t0 = time.time()
    lam = cfg["lam_gr"]
    V = dio.load_acdc(case)
    if V is None:
        return None
    I, gt4, spacing = V["I"], V["gt"], V["spacing"]
    gt = (gt4 == dio.LV).astype(np.int64)
    P = dio.hist_field(I, gt, 2)
    D = -np.log(P + cfg["eps"])
    sI = dio.sigma_I_estimate(I)
    W = dio.weights(I, P, spacing, sI, sigma_P=cfg["sigma_P"], mu_U=cfg["mu_U"])
    g = dio.potts2_graph()
    n = gt.shape
    Estar = float(D.min(0).sum())
    # точный минимум минимальным разрезом
    G = maxflow.Graph[float]()
    nodes = G.add_grid_nodes(n)
    for o, s in enumerate(C.OFFS):
        if tuple(s) < (0, 0, 0):
            continue
        w = np.zeros(n)
        si, sj = dio._pair_slices(n, s)
        w[si] = lam * 0.5 * (W[o, 0][si] + W[o, 1][si])
        stc = np.zeros((3, 3, 3)); stc[s[0] + 1, s[1] + 1, s[2] + 1] = 1
        G.add_grid_edges(nodes, weights=w, structure=stc, symmetric=True)
    m = np.minimum(D[0], D[1])
    G.add_grid_tedges(nodes, D[1] - m, D[0] - m)
    flow = G.maxflow()
    uopt = G.get_grid_segments(nodes).astype(np.int64)
    Emin, _, _ = energy(uopt, g, D, W, lam)
    row = {"dataset": "ACDC", "case": case["id"], "N_ROI": int(gt.size), "E_min": Emin,
           "E_min_check": abs(Emin - (flow + m.sum())) / max(1.0, abs(Emin)), "E_star": Estar}
    u0 = dio.restore(D, g)
    u1, inf1 = run_ogr(u0, g, D, W, P, cfg, lam)
    E1, _, _ = energy(u1, g, D, W, lam)
    lbr = lower_bound(g, D, W, lam, cfg)
    gi1 = gap_info(u1, E1, lbr, g, lam, Estar)
    u2, _ = run_ogr(lbr["th"].argmin(1).reshape(n).astype(np.int64), g, D, W, P, cfg, lam)
    E2, _, _ = energy(u2, g, D, W, lam)
    Eb = min(E1, E2)
    row.update({"E_ogr": E1, "LB": gi1["LB"], "lb_sweeps": lbr["sweeps"], "lb_time": lbr["time"],
                "LB_le_Emin": bool(gi1["LB"] <= Emin + 1e-9 * max(1.0, abs(Emin))),
                "lb_rel_to_min": (Emin - gi1["LB"]) / (Emin - Estar),
                "g_rel_ogr": gi1["g_rel"], "excess_ogr": (E1 - Emin) / (E1 - Estar),
                "excess_ogr_absE": (E1 - Emin) / abs(Emin),
                "E_best": Eb, "excess_best": (Eb - Emin) / (E1 - Estar),
                "best_is_min": bool(Eb <= Emin + 1e-9 * max(1.0, abs(Emin))),
                "diff_vox_best_opt": int(((u2 if E2 < E1 else u1) != uopt).sum()),
                "time": time.time() - t0})
    return row
