"""Эксперименты статьи 7 (разделы 4.1, 4.2 докторской диссертации):
Э1 – сходимость, инвариантность L_A, стационарность, граница числа изменений;
Э2 – правило [58] с нормированными стоимостями против точного приращения (утверждение 4.1);
Э3 – K = 2: метод против точного минимума (минимальный разрез);
Э4 – устойчивость: сертификат стационарности и устойчивость траектории;
Э5 – детерминированность (повторный запуск).
"""
import time

import numpy as np
from scipy import ndimage as ndi

import og_core as og
import og7_core as C
import og7_data as dt
import og7_graph as G
import og7_method as M

CFG = dict(eps=1e-3, lam_gr=0.5, lam_con=1.0, theta0=0.025, thetaU=0.075, thetaq=0.05, tauP=0.9, tauU=0.1,
           tauR=0.1, Nmax=100, deltaE=1e-5, deltaL=5e-4, sigma_P=0.3, mu_U=1.0, n_rep=3,
           e4_noise=(0.01, 0.05, 0.1), e4_shift=(0.1, 0.3, 0.5), e4_traj_mult=(0.5, 2.0, 10.0),
           n_check_dE=30)


# ------------------------------------------------------------------ подготовка задачи
def prepare(case):
    if case["dataset"] == "SYNTH":
        ph = dt.phantom(case["kind"], case["K"], case["spacing"], case["seed"])
        I, ref, spacing, spec = ph["I"], ph["ref"], ph["spacing"], ph["spec"]
        model = dt.gauss_logf(ph["means"], ph["tau"])
        lv = ref == (3 if case["kind"] in ("heart",) else int(ref.max()))
    else:
        V = dt.load_acdc(case)
        if V is None:
            return None
        I, ref, spacing = V["I"], V["ref"], V["spacing"]
        spec = G.spec_acdc()
        model = dt.hist_logf(I, ref, 4)
        lv = ref == 3
    return {"I": I, "ref": ref, "spacing": spacing, "spec": spec, "model": model, "lv": lv}


def problem(V, P, spec, sI, cfg=None):
    cfg = cfg or CFG
    D = -np.log(P + cfg["eps"])
    W = C.build_weights(V["I"], P, V["spacing"], og.INF, sI, og.INF, cfg["sigma_P"], cfg["mu_U"])
    return M.Problem(P, D, W, spec, cfg)


def dice_mean(u, ref, K):
    return float(np.mean([og.dice(u == k, ref == k) for k in range(1, K)]))


# ------------------------------------------------------------------ лемма 4.3: локальные оценки
def beta_local(pb, pb2):
    """β_i = 2 max_k |ΔD_i^k| + 2 λ_gr A_max Σ_{j ∈ N(i)} max_k |Δω_ij^k| и |ϑ_i − ϑ′_i|."""
    lam = pb.cfg["lam_gr"]
    Amax = float(pb.A.max())
    dD = np.abs(pb.D - pb2.D).max(axis=0)
    dWh = np.abs(pb.W - pb2.W).max(axis=1)
    S = np.zeros(dD.shape)
    shape = dD.shape
    for h, s in enumerate(C.HALF13):
        si, sj = [], []
        for n, c in zip(shape, s):
            if c == 1:
                si.append(slice(0, n - 1)); sj.append(slice(1, n))
            elif c == -1:
                si.append(slice(1, n)); sj.append(slice(0, n - 1))
            else:
                si.append(slice(0, n)); sj.append(slice(0, n))
        si, sj = tuple(si), tuple(sj)
        S[si] += dWh[h][si]
        S[sj] += dWh[h][si]
    return 2.0 * dD + 2.0 * lam * Amax * S, np.abs(pb.theta - pb2.theta)


def slice_axis(spacing):
    """Ось между срезами для анизотропного объёма (шаг вдвое и более больше наименьшего), иначе None."""
    sp = np.asarray(spacing, dtype=float)
    return int(np.argmax(sp)) if sp.max() >= 2.0 * sp.min() else None


def noise_direction(P, rng):
    Q = rng.uniform(-1.0, 1.0, P.shape)
    logP = np.log(P + 1e-300)

    def at(s):
        L = logP + s * Q
        L = L - L.max(axis=0)
        e = np.exp(L)
        return e / e.sum(axis=0)
    return at


def _frac_in_dilated(ch, unc, it=3):
    if not ch.any():
        return 1.0
    d = ndi.binary_dilation(unc, structure=np.ones((3, 3, 3)), iterations=it) if unc.any() else unc
    return float((ch & d).sum() / ch.sum())


# ------------------------------------------------------------------ одно исследование
def run_case(case, flags):
    t0 = time.time()
    seed = sum((i + 1) * ord(ch) for i, ch in enumerate(case["id"])) % (2 ** 32)
    rng = np.random.default_rng(seed)
    V = prepare(case)
    if V is None:
        return {"case": case["id"], "error": "нет разметки"}
    I, ref, spec = V["I"], V["ref"], V["spec"]
    K = spec.K
    sI = og.sigma_I_estimate(I, og.Edges(I.shape, V["spacing"], 6))
    P = dt.softmax(V["model"](I))
    pb = problem(V, P, spec, sI)
    meta = {"dataset": case["dataset"], "case": case["id"], "K": K, "shape": "x".join(map(str, I.shape)),
            "N_ROI": int(I.size), "d1": V["spacing"][0], "d2": V["spacing"][1], "d3": V["spacing"][2]}
    out = {"case": case["id"], "meta": meta, "e1": [], "e2": [], "e3": [], "e4": [], "e4t": [], "e5": []}
    base = {"dataset": case["dataset"], "case": case["id"], "K": K}

    # ---------------- Э1
    t1 = time.time()
    u0, src = M.initial(P, spec, CFG["n_rep"], slice_axis(V["spacing"]))
    row = dict(base, N_ROI=int(I.size), init=src, t_init=time.time() - t1)
    if u0 is None:
        out["e1"].append(row); out["time"] = time.time() - t0
        return out
    rel = pb.supports(u0)
    t1 = time.time()
    r = M.run(pb, u0, rel, rule=0, check_each_pass=True)
    t_run = time.time() - t1
    E_lb = float(pb.D.min(axis=0).sum())                     # Σ_i min_k D_i^k ≤ E_OG(u) для всех u
    bound = (r["E0"] - E_lb) / CFG["theta0"]
    drops_ok = all(p["E_drop"] >= CFG["theta0"] * p["changes"] - 1e-9 * max(1.0, abs(p["E"])) for p in r["passes"])
    lab = r["lab"]
    E_chk = pb.energy(lab)
    mg = M.margins(pb, r, rel)
    mrel = mg[rel]
    # выборочная проверка приращения (2.45) полным пересчётом
    err_dE = 0.0
    pts = np.argwhere(rel)
    if len(pts):
        sel = pts[rng.choice(len(pts), size=min(CFG["n_check_dE"], len(pts)), replace=False)]
        st = C.init_state(lab, K, pb.ADJ, spec.sets, pb.wcon)
        Ebase = pb.energy(lab)
        for x, y, z in sel:
            a = int(lab[x, y, z])
            nb = set(lab[max(x - 1, 0):x + 2, max(y - 1, 0):y + 2, max(z - 1, 0):z + 2].ravel().tolist()) | {0}
            for b in sorted(nb - {a}):
                de = C.delta_E(lab, pb.D, pb.W, pb.A, CFG["lam_gr"], pb.wcon, st[3], x, y, z, a, b, st[5], st[6], st[4])
                l2 = lab.copy(); l2[x, y, z] = b
                err_dE = max(err_dE, abs(pb.energy(l2) - Ebase - de))
    row.update({"T": r["T"], "status": r["status"], "changes": r["changes"], "bound_changes": bound,
                "changes_le_bound": bool(r["changes"] <= bound), "E0": r["E0"], "E_out": r["E"],
                "E_lb_unary": E_lb, "monotone_drop_ok": drops_ok, "invariant_LA": r["invariant"],
                "stationary": bool((mrel > 0).all()), "min_margin": float(mrel.min()) if mrel.size else "",
                "E_recalc_err": abs(E_chk - r["E"]) / max(1.0, abs(E_chk)), "dE_abs_err_max": err_dE,
                "n_direct": r["n_direct"], "rel_frac": float(rel.mean()), "t_run": t_run,
                "dice_out": dice_mean(lab, ref, K), "dice_u0": dice_mean(u0, ref, K),
                "dice_argmax": dice_mean(M.argmax_labels(P), ref, K), "hash": M.labels_hash(lab)})
    out["e1"].append(row)

    # ---------------- Э5: повторный запуск
    r2 = M.run(pb, u0, rel, rule=0)
    out["e5"].append(dict(base, same_labels=bool(np.array_equal(r2["lab"], lab)), same_E=bool(r2["E"] == r["E"]),
                          same_T=bool(r2["T"] == r["T"])))

    # ---------------- Э2: правило [58] с нормированными стоимостями
    rN = M.run(pb, u0, rel, rule=1, check_each_pass=True)
    out["e2"].append(dict(base, E_exact=r["E"], E_norm=rN["E"], T_exact=r["T"], T_norm=rN["T"],
                          status_norm=rN["status"], changes_exact=r["changes"], changes_norm=rN["changes"],
                          n_pos_norm=rN["n_pos"], frac_pos_norm=rN["n_pos"] / max(rN["changes"], 1),
                          n_pos_exact=r["n_pos"], rel_diff=(rN["E"] - r["E"]) / max(1.0, abs(r["E"])),
                          invariant_norm=rN["invariant"], dice_exact=dice_mean(lab, ref, K),
                          dice_norm=dice_mean(rN["lab"], ref, K),
                          passes_E_increase=int(sum(1 for p in rN["passes"] if p["E_drop"] < 0))))

    # ---------------- Э3: K = 2 – точный минимум минимальным разрезом
    if flags.get("e3", True):
        lab2 = V["lv"].astype(np.int64)
        Ic = np.clip(I, 0, 1)
        P2 = dt.softmax(dt.hist_logf(Ic, lab2, 2)(Ic))
        pb2 = problem(V, P2, G.spec_acdc_k2(), sI)
        u0b = M.argmax_labels(P2)
        relb = pb2.supports(u0b)
        rb = M.run(pb2, u0b, relb, rule=0)
        relall = np.ones_like(relb)
        rb2 = M.run(pb2, u0b, relall, rule=0)
        Eit = og.Edges(I.shape, V["spacing"], 26)
        pw = []
        for s, si, sj, d in Eit.items:
            h = C.HALF13.index(tuple(s))
            pw.append(CFG["lam_gr"] * 0.5 * (pb2.W[h, 0][si] + pb2.W[h, 1][si]))
        ustar, Estar = og.mincut_potts2(pb2.D, pw, Eit)
        Estar_chk = pb2.energy(ustar.astype(np.int64))
        out["e3"].append(dict(base, E_star=Estar, E_star_check_err=abs(Estar - Estar_chk) / max(1.0, abs(Estar)),
                              E_ogr_supports=rb["E"], E_ogr_all=rb2["E"], E_argmax=pb2.energy(u0b),
                              excess_supports=(rb["E"] - Estar) / abs(Estar),
                              excess_all=(rb2["E"] - Estar) / abs(Estar),
                              excess_argmax=(pb2.energy(u0b) - Estar) / abs(Estar),
                              frac_diff_supports=float((rb["lab"] != ustar).mean()),
                              frac_diff_all=float((rb2["lab"] != ustar).mean()),
                              T_all=rb2["T"], status_all=rb2["status"]))

    # ---------------- Э4: устойчивость
    if flags.get("e4", False):
        sd = float(I[V["lv"]].std()) if V["lv"].any() else 0.1
        perts = [("noise", a) for a in CFG["e4_noise"]] + [("shift", a) for a in CFG["e4_shift"]]
        for kind, a in perts:
            if kind == "noise":
                P2 = noise_direction(P, np.random.default_rng(seed + int(1000 * a)))(a * 10.0)
            else:
                P2 = dt.softmax(V["model"](I + a * sd))
            pbp = problem(V, P2, spec, sI)
            beta, dth = beta_local(pb, pbp)
            unc = rel & ~(mg > beta + dth)                     # без сертификата теоремы 4.4
            mgp = M.margins(pbp, {"lab": lab}, rel)            # стационарность u_out(P) при P′
            nonstat = rel & ~(mgp > 0)
            cert_ok = not bool((nonstat & ~unc).any())
            rw = M.run(pbp, lab, rel, rule=0)                  # тёплый старт
            ch_w = rw["lab"] != lab
            u0p, srcp = M.initial(P2, spec, CFG["n_rep"], slice_axis(V["spacing"]))
            if u0p is not None:
                rc = M.run(pbp, u0p, pbp.supports(u0p), rule=0)
                ch_c = float((rc["lab"] != lab).mean()); Ec = rc["E"]
            else:
                ch_c = ""; Ec = ""
            out["e4"].append(dict(base, perturbation=kind, level=a, delta_P=float(np.abs(P - P2).max()),
                                  n_rel=int(rel.sum()), n_uncert=int(unc.sum()),
                                  frac_uncert=float(unc.sum() / max(rel.sum(), 1)),
                                  n_nonstat=int(nonstat.sum()), cert_ok=cert_ok,
                                  warm_T=rw["T"], warm_status=rw["status"],
                                  frac_changed_warm=float(ch_w.mean()),
                                  warm_changes_near_uncert=_frac_in_dilated(ch_w, unc),
                                  frac_changed_cold=ch_c, E_out=r["E"], E_warm=rw["E"], E_cold=Ec,
                                  init_cold=srcp))
        # устойчивость траектории (теорема 4.3): δ_E = δ_L = 0 и лексикографический порядок обхода
        cfg0 = dict(CFG, deltaE=0.0, deltaL=0.0, order="lex")   # порядок обхода не зависит от поля
        pbt = problem(V, P, spec, sI, cfg0)
        rt = M.run(pbt, u0, rel, rule=0, trace=True)
        tr = rt["trace"]
        if not tr["overflow"]:
            at = noise_direction(P, np.random.default_rng(seed + 1))

            def ok_at(s):
                pbs = problem(V, at(s), spec, sI, cfg0)
                beta, dth = beta_local(pbt, pbs)
                b = beta.ravel(); d = dth.ravel()
                c1 = bool((tr["thr"] > b + d).all())
                c2 = bool((tr["gap"] > 2.0 * b).all())
                Lpi = 6.0 * np.abs(P - pbs.P).max(axis=0)
                am = tr["act_margin"]
                c3 = bool((am[rel] > Lpi[rel]).all())
                return (c1 and c2 and c3), pbs
            lo, hi = 0.0, 1.0
            if ok_at(hi)[0]:
                lo = hi
            else:
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if ok_at(mid)[0]:
                        lo = mid
                    else:
                        hi = mid
                    if lo > 0 and hi - lo < 1e-3 * hi:
                        break
                    if hi < 1e-12:
                        break
            smax = lo
            for mult in CFG["e4_traj_mult"]:
                s = smax * mult if smax > 0 else 0.0
                row4 = dict(base, s_max=smax, mult=mult, n_decisions=int(tr["n"]),
                            min_thr=float(tr["thr"].min()) if len(tr["thr"]) else "",
                            min_gap=float(tr["gap"].min()) if len(tr["gap"]) else "")
                if s <= 0:
                    row4["theorem_applies"] = False
                    out["e4t"].append(row4); continue
                okk, pbs = ok_at(s)
                rs = M.run(pbs, u0, rel, rule=0, trace=True)
                trs = rs["trace"]
                same_order = bool(trs["n"] == tr["n"] and trs["hash"] == tr["hash"])
                same = bool(np.array_equal(rs["lab"], rt["lab"]))
                row4.update(delta_P=float(np.abs(P - pbs.P).max()), theorem_applies=okk, same_order=same_order,
                            same_output=same, frac_changed=float((rs["lab"] != rt["lab"]).mean()),
                            violation=bool(okk and same_order and not same))
                out["e4t"].append(row4)
        else:
            out["e4t"].append(dict(base, overflow=True))
    out["time"] = time.time() - t0
    return out
