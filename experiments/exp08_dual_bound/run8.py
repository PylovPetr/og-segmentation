"""Запуск эксперимента статьи 8.

  python run8.py --quick                 проверка установки (около 5 мин)
  python run8.py                         ACDC из $OG_DATA_ROOT/ACDC + фантомы
  python run8.py --max-cases 0           все исследования ACDC (долго)
"""
import argparse
import csv
import json
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data8 as dio   # noqa: E402
import exp8 as ex     # noqa: E402

VERSION = "2026-10-23b"


def pick_even(cases, n):
    if n is None or n <= 0 or n >= len(cases):
        return cases
    idx = np.unique(np.round(np.linspace(0, len(cases) - 1, n)).astype(int))
    return [cases[i] for i in idx]


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def job(kind, case, cfg):
    try:
        r = ex.exp1(case, cfg) if kind == "e1" else ex.exp2(case, cfg)
        return kind, case["id"], r, None
    except Exception:
        return kind, case["id"], None, traceback.format_exc()


def _vals(rows, key):
    out = []
    for r in rows:
        v = r.get(key)
        if isinstance(v, (bool, np.bool_)):
            v = float(v)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            out.append(v)
    return np.array(out)


def st(rows, key, fmt=".3g"):
    a = _vals(rows, key)
    if a.size == 0:
        return "–"
    return f"{np.median(a):{fmt}}; {a.mean():{fmt}} [{a.min():{fmt}}; {a.max():{fmt}}]"


def cnt(rows, key):
    a = [bool(r.get(key)) for r in rows if key in r]
    return f"{sum(a)}/{len(a)}" if a else "–"


def mx(rows, key):
    a = _vals(rows, key)
    return f"{a.max():.2g}" if a.size else "–"


def summary(path, e1, e2, errors, info):
    L = [f"# Эксперимент статьи 8 (версия {VERSION})", "",
         f"Дата: {info['date']}; Python {info['python']}; numpy {info['numpy']}; numba {info['numba']}", "",
         "Формат чисел: медиана; среднее [минимум; максимум]. g_отн – относительный зазор (4.28); "
         "«после 4.2» – наилучшая из разметок алгоритма 4.2 (шаг 5).", ""]
    groups = []
    acdc = [r for r in e1 if r["dataset"] == "ACDC"]
    if acdc:
        groups.append(("ACDC", acdc))
    for obj in dio.SYN_OBJECTS:
        for sname in dio.SYN_SPACINGS:
            for nz in dio.SYN_NOISE:
                cid = f"{obj}_{sname}_n{int(round(nz * 100)):02d}"
                rr = [r for r in e1 if r["dataset"] == "SYNTH" and r["case"] == cid]
                if rr:
                    groups.append((f"SYNTH {obj}, {sname}, шум {nz}", rr))
    L += ["## Данные", "", "| Группа | n | N_ROI | δ1 × δ2 × δ3, мм (медиана) | |S_отн| | Начальное приближение в L_A |",
          "|---|---|---|---|---|---|"]
    for name, rr in groups:
        L.append(f"| {name} | {len(rr)} | {st(rr, 'N_ROI', '.0f')} | {np.median(_vals(rr, 'd1')):.3g} × "
                 f"{np.median(_vals(rr, 'd2')):.3g} × {np.median(_vals(rr, 'd3')):.3g} | "
                 f"{int(np.median(_vals(rr, 'S_rel')))} | {cnt(rr, 'init_ok')} |")
    ok = [(n, [r for r in rr if r.get("init_ok")]) for n, rr in groups]
    L += ["", "## Э1. Зазор двойственности и двойственно-направленное уточнение", "",
          "| Группа | n | g_отн, ОГР | g_отн, после 4.2 | Улучшено 4.2 | (E_ОГР − E_лучш)/(E_ОГР − E_*) | "
          "Граница доли вокселей, отличных от оптимума (n^д + n̄)/N | То же, мл | Доля E_нп в зазоре |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, rr in ok:
        if not rr:
            continue
        imp = sum(1 for r in rr if r.get("best") == "restart")
        vol = st(rr, "vol_bound_ml_best") if name == "ACDC" else "–"
        L.append(f"| {name} | {len(rr)} | {st(rr, 'g_rel_ogr')} | {st(rr, 'g_rel_best')} | {imp}/{len(rr)} | "
                 f"{st(rr, 'improve_rel')} | {st(rr, 'dist_frac_best')} | {vol} | {st(rr, 'gap_share_Enp')} |")
    L += ["", "### Декодированная разметка (4.30) и утверждение 4.3", "",
          "| Группа | n | E_пар(û^д) − E_lb | Рёбер с несогласием | û^д без запрещённых пар | û^д ∈ L_A | "
          "Причина û^д ∉ L_A | Начальное приближение шага 3 в L_A |", "|---|---|---|---|---|---|---|---|"]
    for name, rr in ok:
        if not rr:
            continue
        reasons = {}
        for r in rr:
            if not r.get("dec_in_LA"):
                reasons[r.get("dec_reason", "")] = reasons.get(r.get("dec_reason", ""), 0) + 1
        rs = "; ".join(f"{k}: {v}" for k, v in reasons.items()) or "–"
        L.append(f"| {name} | {len(rr)} | {st(rr, 'dec_pair_minus_LB')} | {st(rr, 'dec_edges_disagree', '.0f')} | "
                 f"{cnt(rr, 'dec_pair_ok')} | {cnt(rr, 'dec_in_LA')} | {rs} | {cnt(rr, 'restart_init_ok')} |")
    L += ["", "### Локализация зазора и затраты", "",
          "| Группа | Доля вокселей с 90 % зазора | AUC карты зазора против ошибок | Проходов ОГР | Время ОГР, с | "
          "Проходов подъёма | Время подъёма, с |", "|---|---|---|---|---|---|---|"]
    for name, rr in ok:
        if not rr:
            continue
        L.append(f"| {name} | {st(rr, 'vox90_frac')} | {st(rr, 'auc_gapmap_err')} | {st(rr, 'ogr_passes', '.0f')} | "
                 f"{st(rr, 'ogr_time')} | {st(rr, 'lb_sweeps', '.0f')} | {st(rr, 'lb_time')} |")
    L += ["", "### Проверки", "",
          "| Группа | ОГР: u ∈ L_A | Монотонность E_OG | Ошибка ΔE (2.45), макс | N_cc по счётчикам = пересчёт | "
          "E_lb не убывает | E_lb ≥ E_* | Тождество (4.32), макс |", "|---|---|---|---|---|---|---|---|"]
    for name, rr in ok:
        if not rr:
            continue
        nm = sum(1 for r in rr if r.get("ogr_ncc_mismatch", 0) == 0)
        L.append(f"| {name} | {cnt(rr, 'ogr_in_LA')} | {cnt(rr, 'ogr_monotone')} | {mx(rr, 'ogr_dE_err')} | "
                 f"{nm}/{len(rr)} | {cnt(rr, 'lb_monotone')} | {cnt(rr, 'LB_ge_Estar')} | {mx(rr, 'identity_err')} |")
    L += ["", "Справочно (не оценка качества – поле P построено по эталону): средний Dice по классам.", "",
          "| Группа | argmax P | u^(0) | ОГР | После 4.2 |", "|---|---|---|---|---|"]
    for name, rr in ok:
        if not rr:
            continue
        L.append(f"| {name} | {st(rr, 'dice_argmax')} | {st(rr, 'dice_u0')} | {st(rr, 'dice_ogr')} | {st(rr, 'dice_best')} |")
    if e2:
        L += ["", "## Э2. K = 2 (ЛЖ / остальное, модель Поттса): граница и метод против точного минимума", "",
              "| n | E_lb ≤ E_min | (E_min − E_lb)/(E_min − E_*) | (E_ОГР − E_min)/(E_ОГР − E_*) | g_отн, ОГР | "
              "(E_лучш − E_min)/(E_ОГР − E_*) | После 4.2 = E_min | Вокселей, отличных от оптимума | (E_ОГР − E_min)/|E_min| | "
              "Проходов подъёма | Проверка E_min |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        L.append(f"| {len(e2)} | {cnt(e2, 'LB_le_Emin')} | {st(e2, 'lb_rel_to_min')} | {st(e2, 'excess_ogr')} | "
                 f"{st(e2, 'g_rel_ogr')} | {st(e2, 'excess_best')} | {cnt(e2, 'best_is_min')} | "
                 f"{st(e2, 'diff_vox_best_opt', '.0f')} | {st(e2, 'excess_ogr_absE')} | {st(e2, 'lb_sweeps', '.0f')} | "
                 f"{mx(e2, 'E_min_check')} |")
    L += ["", f"Ошибок: {len(errors)} (подробности – errors.txt).", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acdc", default=os.path.join(os.environ.get("OG_DATA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")), "ACDC"))
    ap.add_argument("--out", default="results8")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cases", type=int, default=100, help="исследований ACDC в Э1 (0 - все)")
    ap.add_argument("--e2-max-cases", type=int, default=60, help="исследований ACDC в Э2 (0 - все)")
    ap.add_argument("--lb-sweeps", type=int, default=ex.CFG["lb_sweeps"])
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = dict(ex.CFG)
    cfg["lb_sweeps"] = a.lb_sweeps
    os.makedirs(a.out, exist_ok=True)

    acdc = dio.list_acdc(a.acdc) if a.acdc and os.path.isdir(a.acdc) else []
    if a.acdc and not acdc:
        print(f"ACDC не найден в {a.acdc} – выполняются только фантомы.")
    synth = [] if a.no_synth else dio.list_synthetic()
    if a.quick:
        synth = [c for c in synth if c["id"] in ("heart_iso_n16", "shells3_iso_n08", "layers4_tri_n16")]
        e1c = pick_even(acdc, 2)
        e2c = pick_even(acdc, 1)
        cfg["lb_sweeps"] = min(cfg["lb_sweeps"], 300)
    else:
        e1c = pick_even(acdc, a.max_cases)
        e2c = pick_even(acdc, a.e2_max_cases)
    jobs = [("e1", c) for c in synth] + [("e1", c) for c in e1c] + [("e2", c) for c in e2c]
    print(f"Задач: {len(jobs)} (фантомов {len(synth)}, ACDC Э1 {len(e1c)}, ACDC Э2 {len(e2c)}); процессов {a.workers}")
    import numba, scipy
    info = {"date": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
            "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
            "numba": numba.__version__, "version": VERSION, "args": vars(a), "config": cfg}
    with open(os.path.join(a.out, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)

    e1, e2, errors = [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(job, k, c, cfg) for k, c in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            kind, cid, r, err = fu.result()
            if err:
                errors.append(f"{kind} {cid}\n{err}")
                print(f"[{i}/{len(jobs)}] {kind} {cid}: ОШИБКА")
            elif r is None:
                print(f"[{i}/{len(jobs)}] {kind} {cid}: пропущено")
            else:
                (e1 if kind == "e1" else e2).append(r)
                if kind == "e1":
                    msg = (f"g_отн {r.get('g_rel_ogr', float('nan')):.4f} -> {r.get('g_rel_best', float('nan')):.4f}"
                           if r.get("init_ok") else f"нет начального приближения ({r.get('init_reason')})")
                else:
                    msg = f"(E_ОГР−E_min)/(E_ОГР−E_*) {r['excess_ogr']:.4f}, после 4.2 {r['excess_best']:.4f}"
                el = time.time() - t0
                print(f"[{i}/{len(jobs)}] {kind} {cid}: {msg}; {r.get('time', 0):.0f} с; прошло {el / 60:.1f} мин", flush=True)
            write_csv(os.path.join(a.out, "exp1_gap.csv"), e1)
            write_csv(os.path.join(a.out, "exp2_k2.csv"), e2)
            summary(os.path.join(a.out, "summary.md"), e1, e2, errors, info)
            if errors:
                with open(os.path.join(a.out, "errors.txt"), "w", encoding="utf-8") as f:
                    f.write("\n\n".join(errors))
    print(f"Готово за {(time.time() - t0) / 60:.1f} мин. Итоги – {os.path.join(a.out, 'summary.md')}")


if __name__ == "__main__":
    main()
