"""Эксперимент раздела 5.6 (часть «самокалибровка», разделы 5.1, 5.2) на открытых данных ACDC и M&Ms.

Э1 - теорема 5.1, следствие 5.1, утверждение 5.3, теорема 5.2: аффинная замена шкалы I' = a I + b данных ACDC;
     алгоритм 5.1 на исходных и преобразованных данных; для сравнения - вариант программы 9 (Д9.9).
Э2 - перенос ACDC -> M&Ms по производителям томографов: перенос параметров без изменений, самокалибровка
     (алгоритм 5.1 без разметки цели), «оракул» (настройка по разметке цели тем же оптимизатором, Д9.4);
     оценка на контрольной части цели.
Э3 - ранговая согласованность критериев с точностью: τ_К (5.9) на источнике (выбор весов) и на цели.

Запуск: python run10.py --quick ; python run10.py --workers 4
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import re
import sys
import time
import traceback

import numpy as np

import data10 as dio
import model10 as M
import calib10 as K

RND = 10      # значения критерия округляются до 1e-10: равные в точной арифметике значения сравниваются одинаково
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("OG_DATA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
DEF_ACDC = os.path.join(DATA_ROOT, "ACDC")
DEF_MMS = os.path.join(DATA_ROOT, "MMS")

FULL = {"max_vox": 60000, "n_src_tun": 20, "n_sub": 8, "n_src_ctl": 40, "n_tgt_tun": 16, "n_tgt_ctl": 40,
        "n_set": 32, "n_pop": 12, "n_gen": 8, "n_eval": 60, "n_noise": 2, "c_noise": 0.5,
        "h_nm": 0.1, "dx": 0.01, "dJ": 1e-4, "c_mut": 0.7, "p_cross": 0.9, "seed": 2026,
        "e1_n": 4, "e1_pop": 12, "e1_gen": 4, "e1_eval": 40,
        "e1_affine": [[2.0, 50.0], [0.5, -20.0]]}
QUICK = dict(FULL, max_vox=12000, n_src_tun=4, n_sub=2, n_src_ctl=2, n_tgt_tun=4, n_tgt_ctl=2, n_set=6,
             n_pop=4, n_gen=1, n_eval=8, e1_n=2, e1_pop=4, e1_gen=1, e1_eval=8, n_noise=1)


def log(out, msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(out, "log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")


# ------------------------------------------------------------------ подготовка данных

def split_by_patient(cases, n_a, n_b, seed):
    pats = sorted({c["patient"] for c in cases})
    rng = np.random.default_rng([seed, 7])
    pats = [pats[i] for i in rng.permutation(len(pats))]
    A, B = [], []
    n_a = min(n_a, int(round(len(cases) * n_a / (n_a + n_b))))   # малая выборка - пропорциональное деление
    for p in pats:
        cs = [c for c in cases if c["patient"] == p]
        if len(A) < n_a:
            A += cs
        elif len(B) < n_b:
            B += cs
    return A[:n_a], B[:n_b]


def prep(case, cfg, mode="pct", s_fix=None):
    V = dio.load(case, cfg["max_vox"])
    if V is None:
        return None, None
    V["In"] = M.normalize(V["I"], mode, s_fix)
    Vc = dio.coarse(V)
    Vc["In"] = M.normalize(Vc["I"], mode, s_fix)
    return V, Vc


def heuristic_theta(vols, lo, hi):
    """Начальные параметры источника: квантили 10 % и 90 % интенсивности классов по разметке источника."""
    th = np.empty(9)
    for j, k in enumerate((dio.LV, dio.MYO, dio.RV)):
        x = np.concatenate([V["In"][V["gt"] == k] for V in vols])
        th[2 * j], th[2 * j + 1] = np.percentile(x, 10), np.percentile(x, 90)
    th[6] = 0.1
    th[7] = float(np.median([K_sigmaI(V["In"]) for V in vols]))
    th[8] = 0.5
    return np.clip(th, lo, hi)


def K_sigmaI(I):
    import data8
    return data8.sigma_I_estimate(I)


# ------------------------------------------------------------------ целевые функции

def f_dice(vols, prior, lo, hi):
    def f(x):
        th = M.from_unit(x, lo, hi)
        return round(1.0 - float(np.mean([K.dice_mean(K.segment(V, th, prior), V["gt"]) for V in vols])), RND)
    return f


def f_crit(vols, prior, lo, hi, w, cfg, seed):
    def f(x):
        th = M.from_unit(x, lo, hi)
        rows = [K.criteria(V, th, prior, seed, i, cfg["n_noise"], cfg["c_noise"]) for i, V in enumerate(vols)]
        return round(K.composite(rows, w)[0], RND)
    return f


def opt_cfg(cfg, e1=False):
    if e1:
        return {"n_pop": cfg["e1_pop"], "n_gen": cfg["e1_gen"], "n_eval": cfg["e1_eval"], "h_nm": cfg["h_nm"],
                "dx": cfg["dx"], "dJ": cfg["dJ"], "c_mut": cfg["c_mut"], "p_cross": cfg["p_cross"]}
    return {k: cfg[k] for k in ("n_pop", "n_gen", "n_eval", "h_nm", "dx", "dJ", "c_mut", "p_cross")}


def evaluate(vols, th, prior, tag):
    rows = []
    for V in vols:
        u = K.segment(V, th, prior)
        r = {"variant": tag, "case": V["id"], "vendor": V["vendor"]}
        r.update(K.quality(u, V))
        rows.append(r)
    return rows


# ------------------------------------------------------------------ Э1

def job_e1(args):
    cfg, cases, out = args["cfg"], args["cases"], args["out"]
    t0 = time.time()
    raw = [dio.load(c, cfg["max_vox"]) for c in cases]
    raw = [V for V in raw if V is not None][: cfg["e1_n"]]
    s_fix = float(np.percentile(np.concatenate([V["I"].ravel() for V in raw]), 99))
    def mk(vs, a=1.0, b=0.0):
        res = []
        for V in vs:
            W = dio.affine(V, a, b); W["In"] = M.normalize(W["I"], "fixed", s_fix)
            Wc = dio.coarse(W); Wc["In"] = M.normalize(Wc["I"], "fixed", s_fix)
            res.append((W, Wc))
        return res
    lo, hi = M.box_default()
    src = mk(raw)
    prior = M.spatial_prior([v for v, _ in src])
    th_src = heuristic_theta([v for v, _ in src], lo, hi)
    lo, hi = M.box_around(th_src, lo, hi)
    w = np.full(len(K.CRIT), 1.0 / len(K.CRIT))
    oc = opt_cfg(cfg, e1=True)
    q = lambda vs: np.percentile(np.concatenate([v["In"].ravel() for v, _ in vs]), [25, 50, 75])
    qs = q(src)
    rows = []
    def run(vs, lo_, hi_, th0, tag):
        fv = [v for v, _ in vs]; cv = [c for _, c in vs]
        lg = {}
        x, J = K.algorithm51(f_crit(fv, prior, lo_, hi_, w, cfg, cfg["seed"]),
                             f_crit(cv, prior, lo_, hi_, w, cfg, cfg["seed"]),
                             M.to_unit(th0, lo_, hi_), cfg["seed"], oc, lg)
        return M.from_unit(x, lo_, hi_), J, lg
    th_hat, J_hat, lg_s = run(src, lo, hi, th_src, "src")
    u_src = [K.segment(v, th_hat, prior) for v, _ in src]
    for a, b in cfg["e1_affine"]:
        tgt = mk(raw, a, b)
        qt = q(tgt)
        ah = (qt[2] - qt[0]) / (qs[2] - qs[0]); bh = qt[1] - ah * qs[1]          # (5.14)
        lo2, hi2 = M.H_box(lo, hi, ah, bh)
        th0 = M.H(th_src, ah, bh)
        th_t, J_t, lg_t = run(tgt, lo2, hi2, th0, "tgt")
        u_t = [K.segment(v, th_t, prior) for v, _ in tgt]
        tr_s = np.array([t[0] for t in lg_s["trace"]]); tr_t = np.array([t[0] for t in lg_t["trace"]])
        m = min(len(tr_s), len(tr_t))
        Js = np.array([t[1] for t in lg_s["trace"]]); Jt = np.array([t[1] for t in lg_t["trace"]])
        Hth = M.H(th_hat, a, b / s_fix)
        r = {"a": a, "b": b, "a_hat": ah, "b_hat_scaled": bh, "b_true_scaled": b / s_fix,
             "len_trace_src": len(tr_s), "len_trace_tgt": len(tr_t),
             "max_dx_trace": float(np.max(np.abs(tr_s[:m] - tr_t[:m]))) if m else float("nan"),
             "max_dJ_trace": float(np.max(np.abs(Js[:m] - Jt[:m]))) if m else float("nan"),
             "rel_err_theta": float(np.max(np.abs(th_t - Hth) / np.maximum(np.abs(Hth), 1e-12))),
             "voxel_agree": float(np.mean([np.mean(us == ut) for us, ut in zip(u_src, u_t)])),
             "dice_src": float(np.mean([K.dice_mean(us, v["gt"]) for us, (v, _) in zip(u_src, src)])),
             "dice_tgt": float(np.mean([K.dice_mean(ut, v["gt"]) for ut, (v, _) in zip(u_t, tgt)])),
             "variant": "algorithm 5.1"}
        rows.append(r)
        # вариант программы 9 (без нормированных координат и с относительным начальным симплексом)
        fs = lambda th: f_crit([v for v, _ in src], prior, lo, hi, w, cfg, cfg["seed"])(M.to_unit(np.clip(th, lo, hi), lo, hi))
        ft = lambda th: f_crit([v for v, _ in tgt], prior, lo2, hi2, w, cfg, cfg["seed"])(M.to_unit(np.clip(th, lo2, hi2), lo2, hi2))
        l1, l2 = {}, {}
        p_s, _ = K.nm_prog9(fs, th_src, cfg["e1_eval"], l1)
        p_t, _ = K.nm_prog9(ft, th0, cfg["e1_eval"], l2)
        Hp = M.H(np.clip(p_s, lo, hi), a, b / s_fix)
        ps_c, pt_c = np.clip(p_s, lo, hi), np.clip(p_t, lo2, hi2)
        us9 = [K.segment(v, ps_c, prior) for v, _ in src]; ut9 = [K.segment(v, pt_c, prior) for v, _ in tgt]
        rows.append({"a": a, "b": b, "variant": "program 9 (Д9.9 не выполнена)",
                     "rel_err_theta": float(np.max(np.abs(pt_c - Hp) / np.maximum(np.abs(Hp), 1e-12))),
                     "voxel_agree": float(np.mean([np.mean(x == y) for x, y in zip(us9, ut9)])),
                     "dice_src": float(np.mean([K.dice_mean(x, v["gt"]) for x, (v, _) in zip(us9, src)])),
                     "dice_tgt": float(np.mean([K.dice_mean(y, v["gt"]) for y, (v, _) in zip(ut9, tgt)]))})
    for r in rows:
        r["time_s"] = time.time() - t0
    return {"e1": rows}


# ------------------------------------------------------------------ Э2, Э3 для одного производителя

def job_vendor(args):
    cfg, out, vendor = args["cfg"], args["out"], args["vendor"]
    prior, th_src, w, lo, hi = args["prior"], args["th_src"], args["w"], args["lo"], args["hi"]
    t0 = time.time()
    tun, ctl = split_by_patient(args["cases"], cfg["n_tgt_tun"], cfg["n_tgt_ctl"], cfg["seed"])
    T = [prep(c, cfg) for c in tun]; T = [t for t in T if t[0] is not None]
    C = [prep(c, cfg)[0] for c in ctl]; C = [v for v in C if v is not None]
    if not T or not C:
        raise RuntimeError(f"{vendor}: недостаточно исследований (настроечных {len(T)}, контрольных {len(C)})")
    rng = np.random.default_rng([cfg["seed"], 11])
    sub = [T[i] for i in sorted(rng.permutation(len(T))[: cfg["n_sub"]])]
    fv = [v for v, _ in sub]; cv = [c for _, c in sub]
    x0 = M.to_unit(th_src, lo, hi)
    oc = opt_cfg(cfg)
    lg1, lg2 = {}, {}
    t1 = time.time()
    xs, Js = K.algorithm51(f_crit(fv, prior, lo, hi, w, cfg, cfg["seed"]),
                           f_crit(cv, prior, lo, hi, w, cfg, cfg["seed"]), x0, cfg["seed"], oc, lg1)
    t_sc = time.time() - t1
    t1 = time.time()
    xo, Jo = K.algorithm51(f_dice(fv, prior, lo, hi), f_dice(cv, prior, lo, hi), x0, cfg["seed"], oc, lg2)
    t_or = time.time() - t1
    th_sc, th_or = M.from_unit(xs, lo, hi), M.from_unit(xo, lo, hi)
    rows = []
    for th, tag in ((th_src, "без изменений"), (th_sc, "самокалибровка"), (th_or, "оракул")):
        rows += evaluate(C, th, prior, tag)
    # Э3: ранговая согласованность критериев с точностью на цели (разметка - только для оценки)
    rng = np.random.default_rng([cfg["seed"], 3])
    X = K.lhs(cfg["n_set"], 9, rng)
    Jm, dc = [], []
    for x in X:
        th = M.from_unit(x, lo, hi)
        rr = [K.criteria(V, th, prior, cfg["seed"], i, cfg["n_noise"], cfg["c_noise"], want_quality=True)
              for i, V in enumerate(fv)]
        Jm.append([np.mean([r[c] for r in rr]) for c in K.CRIT]); dc.append(np.mean([r["dice"] for r in rr]))
    Jm = np.array(Jm); dc = np.array(dc)
    tau = {c: K.kendall(-Jm[:, j], dc) for j, c in enumerate(K.CRIT)}
    tau["J (5.8), веса источника"] = K.kendall(-(Jm @ w), dc)
    par = {"vendor": vendor, "n_tun": len(T), "n_ctl": len(C), "n_sub": len(sub),
           "J_sc": Js, "J_or_1mDice": Jo, "time_sc_s": t_sc, "time_or_s": t_or,
           "sc_fine": lg1.get("n_fine"), "sc_coarse": lg1.get("n_coarse"), "sc_stop": lg1.get("nm_stop"),
           "or_fine": lg2.get("n_fine"), "or_stop": lg2.get("nm_stop"), "time_total_s": time.time() - t0}
    for nm, a_, b_, c_ in zip(M.NAMES, th_src, th_sc, th_or):
        par[f"src_{nm}"], par[f"sc_{nm}"], par[f"or_{nm}"] = a_, b_, c_
    return {"vendor": vendor, "rows": rows, "par": par, "tau": tau}


# ------------------------------------------------------------------ сводка

def fmt(x, d=3):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def summary(out, res, meta):
    from scipy.stats import wilcoxon
    L = ["# Эксперимент раздела 5.6: самокалибровка (og_exp10)", ""]
    L.append(f"Данные: {json.dumps(meta['data'], ensure_ascii=False)}")
    L.append(f"Параметры: {json.dumps(meta['cfg'], ensure_ascii=False)}")
    L.append("")
    if res.get("src"):
        s = res["src"]
        L += ["## Источник (ACDC): параметры профиля и выбор весов", "",
              "Θ_д^ист (настройка по разметке настроечной выборки ACDC, Д9.4): " +
              ", ".join(f"{n} = {v:.4g}" for n, v in zip(M.NAMES, s["th_src"])),
              f"Веса ω̂ (5.9) по {'/'.join(K.CRIT)}: {', '.join(f'{v:.2f}' for v in s['w'])}; τ_К = {s['tau_best']:.3f}",
              f"Dice на контрольной части ACDC при Θ_д^ист: {fmt(s['dice_ctl'])} (n = {s['n_ctl']})", ""]
    if res.get("e1"):
        L += ["## Э1. Аффинная замена шкалы (теорема 5.1, следствие 5.1, утверждение 5.3, теорема 5.2)", "",
              "| a | b | Вариант | â | max Δx по траектории | max ΔJ | отн. ошибка Θ̂′ − ℋΘ̂ | совпадение вокселей | Dice источник | Dice цель |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in res["e1"]:
            L.append(f"| {r['a']} | {r['b']} | {r['variant']} | {fmt(r.get('a_hat'), 6)} | {fmt(r.get('max_dx_trace'), 6)} | "
                     f"{fmt(r.get('max_dJ_trace'), 6)} | {fmt(r.get('rel_err_theta'), 6)} | {fmt(r.get('voxel_agree'), 6)} | "
                     f"{fmt(r.get('dice_src'))} | {fmt(r.get('dice_tgt'))} |")
        L.append("")
    if res.get("vendors"):
        L += ["## Э2. Перенос ACDC → M&Ms по производителям (контрольная часть цели)", "",
              "| Производитель | n | Вариант | Dice (среднее ± СКО) | Dice ЛЖ | Dice МЛЖ | Dice ПЖ | HD95 ЛЖ, мм (медиана) | Ошибка объёма ЛЖ (медиана) |",
              "|---|---|---|---|---|---|---|---|---|"]
        tests = []
        for v in res["vendors"]:
            by = {}
            for r in v["rows"]:
                by.setdefault(r["variant"], []).append(r)
            for tag in ("без изменений", "самокалибровка", "оракул"):
                rr = by.get(tag, [])
                if not rr:
                    continue
                d = np.array([r["dice"] for r in rr])
                L.append(f"| {v['vendor']} | {len(rr)} | {tag} | {fmt(np.nanmean(d))} ± {fmt(np.nanstd(d))} | "
                         f"{fmt(np.nanmean([r['dice_LV'] for r in rr]))} | {fmt(np.nanmean([r['dice_MYO'] for r in rr]))} | "
                         f"{fmt(np.nanmean([r['dice_RV'] for r in rr]))} | {fmt(np.nanmedian([r['hd95_LV'] for r in rr]), 2)} | "
                         f"{fmt(np.nanmedian([r['vol_err_LV'] for r in rr]))} |")
            a = np.array([r["dice"] for r in by.get("без изменений", [])])
            b = np.array([r["dice"] for r in by.get("самокалибровка", [])])
            c = np.array([r["dice"] for r in by.get("оракул", [])])
            def wp(x, y):
                try:
                    return float(wilcoxon(x, y, zero_method="zsplit").pvalue) if len(x) > 1 and np.any(x != y) else float("nan")
                except Exception:
                    return float("nan")
            gap = (np.nanmean(b) - np.nanmean(a)) / (np.nanmean(c) - np.nanmean(a)) if np.nanmean(c) != np.nanmean(a) else float("nan")
            tests.append((v["vendor"], np.nanmedian(b - a), wp(b, a), np.nanmedian(c - b), wp(c, b), gap))
        L += ["", "Парные сравнения (критерий Уилкоксона, Dice по исследованиям):", "",
              "| Производитель | медиана (самокалибровка − без изменений) | p | медиана (оракул − самокалибровка) | p | доля разрыва, закрытая самокалибровкой |",
              "|---|---|---|---|---|---|"]
        for t in tests:
            L.append(f"| {t[0]} | {fmt(t[1])} | {fmt(t[2], 4)} | {fmt(t[3])} | {fmt(t[4], 4)} | {fmt(t[5])} |")
        L += ["", "## Э3. τ_К (5.9) между −J_m и средним Dice на точках Π_Θ", "",
              "| Источник / цель | " + " | ".join(K.CRIT) + " | J (5.8) |", "|---" * (len(K.CRIT) + 2) + "|"]
        if res.get("src"):
            ts = res["src"]["tau"]
            L.append("| ACDC (выбор весов) | " + " | ".join(fmt(ts[c]) for c in K.CRIT) + f" | {fmt(res['src']['tau_best'])} |")
        for v in res["vendors"]:
            L.append(f"| {v['vendor']} | " + " | ".join(fmt(v["tau"][c]) for c in K.CRIT) +
                     f" | {fmt(v['tau']['J (5.8), веса источника'])} |")
        L += ["", "Время и число вычислений критерия:", "",
              "| Производитель | самокалибровка, с | вычислений (исходный / грубый уровень) | оракул, с | остановка |",
              "|---|---|---|---|---|"]
        for v in res["vendors"]:
            p = v["par"]
            L.append(f"| {p['vendor']} | {fmt(p['time_sc_s'], 0)} | {p['sc_fine']} / {p['sc_coarse']} | {fmt(p['time_or_s'], 0)} | {p['sc_stop']} |")
    L += ["", "Ограничения: область интереса – параллелепипед эталонной разметки с отступом (одинаково для всех вариантов); "
          "Θ_д эксперимента – 9 параметров (a_k, c_k, δ, σ_I, λ_gr), остальные – Θ_стр; оператор (2.6) – признаки η и ϖ."]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ------------------------------------------------------------------ главная функция

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acdc", default=DEF_ACDC)
    ap.add_argument("--mms", default=DEF_MMS)
    ap.add_argument("--out", default=os.path.join(HERE, "results10"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--describe", action="store_true", help="только показать найденные данные")
    ap.add_argument("--no-e1", action="store_true")
    ap.add_argument("--vendors", default="", help="через запятую; по умолчанию - все")
    a = ap.parse_args()
    cfg = dict(QUICK if a.quick else FULL)
    os.makedirs(a.out, exist_ok=True)
    info = dio.describe(a.acdc, a.mms)
    log(a.out, f"Найдено: {json.dumps(info, ensure_ascii=False)}")
    if a.describe:
        return
    if info["acdc_files"] == 0:
        sys.exit(f"ACDC не найден в {a.acdc}: нужны файлы patientXXX_frameYY.nii.gz и ..._gt.nii.gz")
    t0 = time.time()
    res, errors = {}, []
    acdc = dio.list_acdc(a.acdc)
    src_tun, src_ctl = split_by_patient(acdc, cfg["n_src_tun"], cfg["n_src_ctl"], cfg["seed"])
    log(a.out, f"ACDC: настроечная часть {len(src_tun)}, контрольная {len(src_ctl)} кадров")
    S = [prep(c, cfg) for c in src_tun]; S = [s for s in S if s[0] is not None]
    lo, hi = M.box_default()
    prior = M.spatial_prior([v for v, _ in S])
    rng = np.random.default_rng([cfg["seed"], 5])
    sub = [S[i] for i in sorted(rng.permutation(len(S))[: cfg["n_sub"]])]
    fv = [v for v, _ in sub]; cv = [c for _, c in sub]
    th0 = heuristic_theta([v for v, _ in S], lo, hi)
    lg = {}
    x, _ = K.algorithm51(f_dice(fv, prior, lo, hi), f_dice(cv, prior, lo, hi), M.to_unit(th0, lo, hi),
                         cfg["seed"], opt_cfg(cfg), lg)
    th_src = M.from_unit(x, lo, hi)
    lo, hi = M.box_around(th_src, lo, hi)          # Π_Θ профиля источника
    log(a.out, "Профиль источника: " + ", ".join(f"{n}={v:.4g}" for n, v in zip(M.NAMES, th_src)))
    X = K.lhs(cfg["n_set"], 9, np.random.default_rng([cfg["seed"], 3]))
    Jm, dc = [], []
    for xx in X:
        th = M.from_unit(xx, lo, hi)
        rr = [K.criteria(V, th, prior, cfg["seed"], i, cfg["n_noise"], cfg["c_noise"], want_quality=True)
              for i, V in enumerate(fv)]
        Jm.append([np.mean([r[c] for r in rr]) for c in K.CRIT]); dc.append(np.mean([r["dice"] for r in rr]))
    Jm = np.array(Jm); dc = np.array(dc)
    w, tau_best, _ = K.choose_weights(Jm, dc)
    tau_src = {c: K.kendall(-Jm[:, j], dc) for j, c in enumerate(K.CRIT)}
    log(a.out, f"Веса ω̂ = {w.tolist()}, τ_К = {tau_best:.3f}")
    Cs = [prep(c, cfg)[0] for c in src_ctl]; Cs = [v for v in Cs if v is not None]
    src_rows = evaluate(Cs, th_src, prior, "источник")
    res["src"] = {"th_src": th_src.tolist(), "w": w.tolist(), "tau_best": tau_best, "tau": tau_src,
                  "dice_ctl": float(np.mean([r["dice"] for r in src_rows])) if src_rows else float("nan"),
                  "n_ctl": len(src_rows)}
    write_csv(os.path.join(a.out, "e2_source_control.csv"), src_rows)
    write_csv(os.path.join(a.out, "e3_source_grid.csv"),
              [dict({"point": i, "dice": float(dc[i])}, **{c: float(Jm[i, j]) for j, c in enumerate(K.CRIT)})
               for i in range(len(dc))])
    jobs = []
    if not a.no_e1:
        jobs.append((job_e1, {"cfg": cfg, "cases": src_tun, "out": a.out}))
    mms = dio.expand(dio.list_mms(a.mms)) if os.path.isdir(a.mms) else []
    vendors = sorted({c["vendor"] for c in mms})
    if a.vendors:
        vendors = [v for v in vendors if v in a.vendors.split(",")]
    for v in vendors:
        jobs.append((job_vendor, {"cfg": cfg, "out": a.out, "vendor": v, "cases": [c for c in mms if c["vendor"] == v],
                                  "prior": prior, "th_src": th_src, "w": w, "lo": lo, "hi": hi}))
    log(a.out, f"Задания: {'Э1, ' if not a.no_e1 else ''}производители {vendors}")
    res["vendors"] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, min(a.workers, len(jobs)))) as pool:
        futs = [pool.apply_async(_safe, (fn, ar)) for fn, ar in jobs]
        for fu in futs:
            r = fu.get()
            if "error" in r:
                errors.append(r["error"]); log(a.out, "ОШИБКА: " + r["error"].splitlines()[-1])
                continue
            if "e1" in r:
                res["e1"] = r["e1"]; write_csv(os.path.join(a.out, "e1_affine.csv"), r["e1"]); log(a.out, "Э1 готов")
            else:
                res["vendors"].append(r)
                write_csv(os.path.join(a.out, "e2_" + re.sub(r"[^A-Za-z0-9-]+", "_", r["vendor"]) + "_cases.csv"), r["rows"])
                log(a.out, f"Производитель {r['vendor']} готов")
            write_csv(os.path.join(a.out, "e2_params.csv"), [v["par"] for v in res["vendors"]])
            summary(a.out, res, {"data": info, "cfg": cfg})
    meta = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
            "time_total_s": time.time() - t0, "cfg": cfg, "data": info}
    try:
        import numba, scipy, nibabel
        meta.update({"numba": numba.__version__, "scipy": scipy.__version__, "nibabel": nibabel.__version__})
    except Exception:
        pass
    with open(os.path.join(a.out, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    if errors:
        with open(os.path.join(a.out, "errors.txt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(errors))
    summary(a.out, res, {"data": info, "cfg": cfg})
    log(a.out, f"Готово за {time.time() - t0:.0f} с; результаты - {a.out}")


def _safe(fn, ar):
    try:
        return fn(ar)
    except Exception:
        return {"error": traceback.format_exc()}


if __name__ == "__main__":
    main()
