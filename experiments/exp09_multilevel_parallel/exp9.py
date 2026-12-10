"""Эксперименты статьи 9 для одного объёма.

Э1 (теорема 4.7, следствие 4.3): точность огрубления - E^<n+1>(u) = E^<n>(pr u) и равносильность принадлежности
   L_A на соседних уровнях для разметок: начальной грубого уровня, результата грубого уровня, разметки по минимуму
   стоимостей (обычно недопустимой) и её восстановленной версии.
Э2 (теорема 4.8): алгоритм 4.3 против алгоритма 4.1 на исходном уровне - время, E_OG, проходы, размер полосы,
   монотонность цепочки (4.43), принадлежность L_A.
Э3 (теорема 4.9): алгоритм 4.4 на 1, 2, 4, ... потоках и алгоритм 4.1 с порядком по цветам - побитовое совпадение
   разметок и значений функционала, время фаз, ускорение; алгоритм 4.1 с порядком по приоритетам - для сравнения.
Э4 (утверждение 4.4, лемма 4.9): время контрольного прохода на воксель, сумма размеров уровней, пиковая память
   (запускается отдельно на сериях разрешения).
Э5 (замечание 4.4): двойственный подъём на уровне 0 из p = 0 и из продолжения pr p переменных уровня 1.
"""
import hashlib
import resource
import sys
import time

import numpy as np

import og9_core as C
import og9_data as dio
import og9_method as M


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def h(u):
    return hashlib.sha256(np.ascontiguousarray(u.astype(np.int8)).tobytes()).hexdigest()[:16]


def dice_mean(u, gt, K):
    ds = []
    for k in range(1, K):
        a, b = u == k, gt == k
        s = a.sum() + b.sum()
        if s:
            ds.append(2.0 * (a & b).sum() / s)
    return float(np.mean(ds)) if ds else float("nan")


def prepare(case, cfg, max_vox):
    """Объём, эталон, поле P, граф, уровень 0. Для KiTS21 case содержит пути исследования и номер почки."""
    if case["dataset"] == "MMWHS":
        V = dio.load_mmwhs(case, max_vox)
        if V is None:
            return None
        K, kind = 8, "heart8"
    elif case["dataset"] == "KITS":
        rois = dio.load_kits_kidneys(case["kits"], max_vox, sub=case["sub"])
        if not rois:
            return None
        V = rois[0]
        K, kind = 4, "kidney"
    else:
        gt, K, mu = dio.phantom(case["object"], case["n"])
        I, P = dio.phantom_field(gt, K, mu, case["noise"])
        V = {"I": I, "gt": gt, "spacing": (1.0, 1.0, 1.0), "factor": [1, 1, 1], "P": P}
        kind = "heart4" if case["object"] == "heart" else "kidney"
    I, gt, sp = V["I"], V["gt"], V["spacing"]
    P = V["P"] if "P" in V else dio.hist_field(I, gt, K)
    g = dio.graph_for(kind, sp, cfg["lam_con"])
    lv0 = M.make_level0(I, P, sp, g, cfg, dio.sigma_I_estimate(I))
    return {"lv0": lv0, "gt": gt, "K": K, "g": g, "spacing": sp, "factor": V.get("factor"), "kind": kind}


def base_row(case, S):
    lv = S["lv0"]
    return {"dataset": case["dataset"], "case": case["id"], "K": S["K"], "N_ROI": lv.N,
            "n1": lv.shape[0], "n2": lv.shape[1], "n3": lv.shape[2],
            "d1": S["spacing"][0], "d2": S["spacing"][1], "d3": S["spacing"][2],
            "S_rel": int(S["g"].rel.sum())}


# ------------------------------------------------------------------ Э1, Э2

def exp12(case, cfg, max_vox):
    t0 = time.time()
    S = prepare(case, cfg, max_vox)
    if S is None:
        return None
    lv0, gt, K, g = S["lv0"], S["gt"], S["K"], S["g"]
    row = base_row(case, S)
    levels, tb = M.build_levels(lv0, cfg, cfg["levels"])
    row["levels"] = len(levels)
    row["build_time"] = tb
    row["sumN_over_N"] = sum(l.N for l in levels) / lv0.N
    row["io"] = ";".join("".join(str(int(v)) for v in l.io) for l in levels[1:])
    # Э1: точность огрубления на соседних уровнях
    e1_err, e1_agree, e1_tot = 0.0, 0, 0
    for n in range(len(levels) - 1):
        fine, coarse = levels[n], levels[n + 1]
        tests = []
        am = coarse.D.argmin(0).astype(np.int64)
        tests.append(am)
        r = dio.restore(coarse.D, g)
        if r is not None:
            tests.append(r)
        rng = np.random.default_rng(n)
        if r is not None:
            pert = r.copy()
            m = rng.random(pert.shape) < 0.01
            pert[m] = rng.integers(0, K, int(m.sum()))
            tests.append(pert)
        for uc in tests:
            uf = M.prolong(uc, fine.shape, coarse.io)
            Ec, okc = M.energy(uc, coarse, cfg)
            Ef, okf = M.energy(uf, fine, cfg)
            if okc and okf:
                e1_err = max(e1_err, abs(Ec - Ef) / max(1.0, abs(Ef)))
            a = M.in_LA(uc, coarse, cfg)[0]
            b = M.in_LA(uf, fine, cfg)[0]
            e1_tot += 1
            e1_agree += int(a == b)
    row["e1_energy_relerr"] = e1_err
    row["e1_LA_agree"] = f"{e1_agree}/{e1_tot}"
    row["e1_LA_agree_all"] = bool(e1_agree == e1_tot)
    row["wdtype"] = str(levels[1].Wst.dtype) if len(levels) > 1 else ""
    # Э2: одноуровневый метод (алгоритм 4.1)
    u0 = dio.restore(lv0.D, g)
    ok0, why0 = M.in_LA(u0, lv0, cfg)
    row["sl_init_ok"] = bool(ok0); row["sl_init_reason"] = why0
    if ok0:
        rel = ~M.fixed_mask(u0, lv0, cfg)
        u1, i1 = M.run_ogr(u0, lv0, cfg, rel, "priority", 1, verify=False)
        row.update({"sl_time": i1["time"], "sl_passes": i1["passes"], "sl_changes": i1["changes"],
                    "sl_active": i1["active"], "sl_stop": i1["stop"], "sl_E": i1["E"], "sl_dE_err": i1["dE_err"],
                    "sl_ncc_mismatch": i1["ncc_mismatch"], "sl_in_LA": M.in_LA(u1, lv0, cfg)[0],
                    "sl_dice": dice_mean(u1, gt, K), "sl_bfs": i1["bfs"]})
    # Э2: многоуровневая схема (алгоритм 4.3)
    if len(levels) > 1:
        u3, r3 = M.multilevel(levels, cfg, dio.restore, "priority", 1, verify=False)
        row["ml_init_ok"] = r3["init_ok"]
        if u3 is not None:
            Estar = float(lv0.D.min(0).sum())
            row.update({"ml_time": r3["time"] + tb, "ml_time_solve": r3["time"], "ml_E": r3["E"],
                        "ml_chain_ok": r3["chain_ok"], "ml_chain_err": r3["chain_err"], "ml_expand": r3["expand"],
                        "ml_final_passes": r3["final"]["passes"], "ml_final_changes": r3["final"]["changes"],
                        "ml_final_time": r3["final"]["time"], "ml_final_stop": r3["final"]["stop"],
                        "ml_in_LA": M.in_LA(u3, lv0, cfg)[0], "ml_dice": dice_mean(u3, gt, K),
                        "ml_dE_err": r3["final"]["dE_err"], "E_star": Estar})
            for pl in r3["per_level"]:
                n = pl["n"]
                row[f"ml_L{n}_passes"] = pl["passes"]; row[f"ml_L{n}_time"] = pl["time"]
                row[f"ml_L{n}_band_frac"] = pl["band"] / pl["N"]; row[f"ml_L{n}_E"] = pl["E"]
            row["ml_E_chain_mono"] = bool(all(r3["per_level"][k + 1]["E"] <= r3["per_level"][k]["E"] + 1e-9 *
                                              max(1.0, abs(r3["per_level"][k]["E"]))
                                              for k in range(len(r3["per_level"]) - 1))
                                          and r3["E"] <= r3["per_level"][-1]["E"] + 1e-9 * max(1.0, abs(r3["E"])))
            if "sl_E" in row:
                row["ml_vs_sl_relE"] = (r3["E"] - row["sl_E"]) / max(row["sl_E"] - Estar, 1e-12)
                row["ml_vs_sl_diff_frac"] = float((u3 != u1).mean())
                row["speedup_ml"] = row["sl_time"] / row["ml_time"]
    row["dice_argmax"] = dice_mean(lv0.P.argmax(0), gt, K)
    row["time"] = time.time() - t0
    row["peak_rss_mb"] = peak_rss_mb()
    return row


# ------------------------------------------------------------------ Э3

def exp3(case, cfg, max_vox, threads_list):
    S = prepare(case, cfg, max_vox)
    if S is None:
        return None
    lv0, g = S["lv0"], S["g"]
    row = base_row(case, S)
    u0 = dio.restore(lv0.D, g)
    if not M.in_LA(u0, lv0, cfg)[0]:
        row["init_ok"] = False
        return row
    row["init_ok"] = True
    rel = ~M.fixed_mask(u0, lv0, cfg)
    up, ip = M.run_ogr(u0, lv0, cfg, rel, "priority", 1, verify=False)
    uc, ic = M.run_ogr(u0, lv0, cfg, rel, "color", 1, verify=False)
    row.update({"prio_time": ip["time"], "prio_E": ip["E"], "prio_passes": ip["passes"],
                "color_time": ic["time"], "color_E": ic["E"], "color_passes": ic["passes"], "color_hash": h(uc),
                "prio_vs_color_diff_frac": float((up != uc).mean())})
    hashes, Es = [], []
    for p in threads_list:
        ua, ia = M.run_ogr(u0, lv0, cfg, rel, "parallel", p, verify=False)
        row[f"par{p}_time"] = ia["time"]
        row[f"par{p}_ta"] = ia["t_a"]
        row[f"par{p}_tb"] = ia["t_b"]
        row[f"par{p}_listed_frac"] = ia["listed"] / max(ia["active"], 1)
        hashes.append(h(ua)); Es.append(ia["E"])
        row[f"par{p}_same_as_color"] = bool(h(ua) == row["color_hash"] and ia["E"] == ic["E"]
                                            and ia["passes"] == ic["passes"])
    row["par_all_identical"] = bool(len(set(hashes)) == 1 and len(set(Es)) == 1)
    row["par_E_bits"] = float(Es[0]).hex()
    p1 = threads_list[0]
    for p in threads_list:
        row[f"speedup_{p}"] = row[f"par{p1}_time"] / row[f"par{p}_time"]
    row["in_LA"] = M.in_LA(ua, lv0, cfg)[0]
    return row


# ------------------------------------------------------------------ Э4

def exp4(case, cfg, max_vox, threads, full_max=1_000_000):
    t0 = time.time()
    S = prepare(case, cfg, max_vox)
    if S is None:
        return None
    lv0, g = S["lv0"], S["g"]
    row = base_row(case, S)
    row["max_vox"] = max_vox
    u0 = dio.restore(lv0.D, g)
    if not M.in_LA(u0, lv0, cfg)[0]:
        row["init_ok"] = False
        return row
    row["init_ok"] = True
    rel = ~M.fixed_mask(u0, lv0, cfg)
    # контрольный проход по всей Ω_rel: время на воксель для алгоритмов 4.1 (1 поток) и 4.4 (threads потоков)
    c1 = dict(cfg); c1["Nmax"] = 1
    for mode, p, tag in (("priority", 1, "seq"), ("parallel", threads, "par")):
        uu, ii = M.run_ogr(u0, lv0, dict(c1, tauR=-1.0), rel, mode, p, verify=False)
        row[f"pass_{tag}_time"] = ii["time"]
        row[f"pass_{tag}_us_per_vox"] = 1e6 * ii["time"] / max(int(rel.sum()), 1)
    levels, tb = M.build_levels(lv0, cfg, cfg["levels"])
    row["build_time"] = tb
    row["build_us_per_vox"] = 1e6 * tb / lv0.N
    row["sumN_over_N"] = sum(l.N for l in levels) / lv0.N
    if lv0.N <= full_max:
        u1, i1 = M.run_ogr(u0, lv0, cfg, rel, "priority", 1, verify=False)
        u3, r3 = M.multilevel(levels, cfg, dio.restore, "priority", 1, verify=False)
        row["sl_time"] = i1["time"]
        row["ml_time"] = (r3["time"] + tb) if u3 is not None else float("nan")
        row["sl_passes"] = i1["passes"]
    row["peak_rss_mb"] = peak_rss_mb()
    row["time"] = time.time() - t0
    return row


# ------------------------------------------------------------------ Э5

def exp5(case, cfg, max_vox, sweeps_c, sweeps_f, marks=(10, 25, 50, 100, 200, 400)):
    S = prepare(case, cfg, max_vox)
    if S is None:
        return None
    lv0, g = S["lv0"], S["g"]
    row = base_row(case, S)
    levels, _ = M.build_levels(lv0, cfg, 2)
    if len(levels) < 2:
        return row
    lv1 = levels[1]
    lam = cfg["lam_gr"]
    Fi = np.where(g.F, np.inf, 0.0)
    # уровень 1: подъём из p = 0
    ei1, ej1, we1, er1, eo1 = C.edge_list(np.array(lv1.shape, np.int64), g.K, g.rel, C.OFFS, *lv1.wargs())
    th1 = np.ascontiguousarray(lv1.D.reshape(g.K, -1).T.astype(np.float64))
    dl1 = np.zeros((ei1.size, 2, g.K))
    hist1 = np.zeros(sweeps_c)
    t1 = time.time()
    C.dual_ascent(th1, ei1, ej1, we1, er1, lam, g.A, Fi, dl1, sweeps_c, hist1)
    row["coarse_time"] = time.time() - t1
    lb1 = C.dual_value(th1, ei1, ej1, we1, er1, lam, g.A, g.F, dl1)
    # уровень 0: рёбра и индекс рёбер уровня 1
    ei0, ej0, we0, er0, eo0 = C.edge_list(np.array(lv0.shape, np.int64), g.K, g.rel, C.OFFS, *lv0.wargs())
    ceidx = C.edge_index_map(np.array(lv1.shape, np.int64), C.OFFS, C.OPOS)
    th0p = np.empty((lv0.N, g.K)); dl0p = np.empty((ei0.size, 2, g.K))
    C.prolong_dual(np.array(lv0.shape, np.int64), lv1.io, C.OFFS, C.OPOS, C.OPP, C.CODE2OFF, ei0, ej0, we0, dl1,
                   ceidx, we1, lv0.D, dl0p, th0p)
    lb0_pr = C.dual_value(th0p, ei0, ej0, we0, er0, lam, g.A, g.F, dl0p)
    Estar0 = float(lv0.D.min(0).sum())
    row.update({"lb1": lb1, "lb0_prolonged": lb0_pr, "E_star0": Estar0,
                "ineq_ok": bool(lb0_pr <= lb1 + 1e-9 * max(1.0, abs(lb1)))})
    res = {}
    for tag in ("zero", "warm"):
        if tag == "zero":
            th = np.ascontiguousarray(lv0.D.reshape(g.K, -1).T.astype(np.float64)); dl = np.zeros((ei0.size, 2, g.K))
        else:
            th = th0p.copy(); dl = dl0p.copy()
        hist = np.zeros(sweeps_f)
        t1 = time.time()
        C.dual_ascent(th, ei0, ej0, we0, er0, lam, g.A, Fi, dl, sweeps_f, hist)
        row[f"{tag}_time"] = time.time() - t1
        res[tag] = np.maximum(hist, Estar0)
        for mk in marks:
            if mk <= sweeps_f:
                row[f"{tag}_lb_{mk}"] = float(res[tag][mk - 1])
    ref = max(res["zero"][-1], res["warm"][-1])
    for tag in ("zero", "warm"):
        gapfrac = (ref - res[tag]) / max(ref - Estar0, 1e-12)
        idx = np.nonzero(gapfrac <= 0.01)[0]
        row[f"{tag}_sweeps_to_1pct"] = int(idx[0] + 1) if idx.size else -1
        for mk in marks:
            if mk <= sweeps_f:
                row[f"{tag}_gapfrac_{mk}"] = float(gapfrac[mk - 1])
    return row
