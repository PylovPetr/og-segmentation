"""Запуск экспериментов статьи 7 (многоклассовый метод ОГР: сходимость и устойчивость).

Примеры:
  python run7.py --quick
  python run7.py --workers 4                 (ACDC из $OG_DATA_ROOT/ACDC и фантомы)
"""
import argparse
import csv
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import og7_data as dt          # noqa: E402
import og7_exp as ex           # noqa: E402

VERSION = "2026-10-23b"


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


def pick_even(cases, n):
    if not n or n >= len(cases):
        return cases
    idx = np.unique(np.round(np.linspace(0, len(cases) - 1, n)).astype(int))
    return [cases[i] for i in idx]


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def q(vals, fmt="{:.3g}"):
    v = np.array([x for x in (_f(a) for a in vals) if x is not None])
    if v.size == 0:
        return "–"
    return (fmt + "; " + fmt + " [" + fmt + "; " + fmt + "]").format(np.median(v), v.mean(), v.min(), v.max())


def cnt(rows, key):
    return f"{sum(1 for r in rows if r.get(key) is True)}/{len(rows)}"


def summary(out, R, meta, errors, info):
    L = [f"# Эксперимент статьи 7 (версия {VERSION})", "",
         f"Дата: {info['date']}; Python {info['python']}; numpy {info['numpy']}; numba {info['numba']}", "",
         "Формат чисел: медиана; среднее [минимум; максимум].", ""]
    groups = lambda rows: sorted({(r["dataset"], r.get("K")) for r in rows})   # noqa: E731
    e1 = R["e1"]
    L += ["## Э1. Сходимость, инвариантность, стационарность (теоремы 4.1, 4.2)", "",
          "| Набор | K | n | Начальное приближение (макс./восст./свид./отказ) | Проходов T | Изменений | "
          "Изменений / граница | Монотонность | u^(t) ∈ L_A | Стационарность | Ошибка ΔE (2.45), абс. | Прямых проверок | Время, с |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds, K in groups(e1):
        rr = [r for r in e1 if r["dataset"] == ds and r.get("K") == K]
        ok = [r for r in rr if "T" in r]
        src = [sum(1 for r in rr if r["init"] == s) for s in ("максимум", "восстановление", "свидетель", "отказ")]
        ratio = [r["changes"] / r["bound_changes"] for r in ok if r["bound_changes"] > 0]
        L.append(f"| {ds} | {K} | {len(rr)} | {'/'.join(map(str, src))} | {q([r['T'] for r in ok])} | "
                 f"{q([r['changes'] for r in ok])} | {q(ratio)} | {cnt(ok, 'monotone_drop_ok')} | "
                 f"{cnt(ok, 'invariant_LA')} | {cnt(ok, 'stationary')} | "
                 f"{max([r['dE_abs_err_max'] for r in ok], default=float('nan')):.1e} | "
                 f"{q([r['n_direct'] for r in ok])} | {q([r['t_run'] for r in ok])} |")
    L += ["", "Справочно (не оценка качества – поле P построено по эталону): средний Dice по классам.", "",
          "| Набор | K | argmax P | u^(0) | u_out |", "|---|---|---|---|---|"]
    for ds, K in groups(e1):
        ok = [r for r in e1 if r["dataset"] == ds and r.get("K") == K and "T" in r]
        L.append(f"| {ds} | {K} | {q([r['dice_argmax'] for r in ok])} | {q([r['dice_u0'] for r in ok])} | "
                 f"{q([r['dice_out'] for r in ok])} |")
    e2 = R["e2"]
    L += ["", "## Э2. Правило [58] с нормированными стоимостями (утверждение 4.1)", "",
          "| Набор | K | n | Доля принятых изменений с ΔE_OG > 0 | Исследований с такими изменениями | "
          "(E_норм − E_точн)/|E_точн| | Исследований с E_норм > E_точн | Проходов (норм.) |",
          "|---|---|---|---|---|---|---|---|"]
    for ds, K in groups(e2):
        rr = [r for r in e2 if r["dataset"] == ds and r.get("K") == K]
        L.append(f"| {ds} | {K} | {len(rr)} | {q([r['frac_pos_norm'] for r in rr])} | "
                 f"{sum(1 for r in rr if r['n_pos_norm'] > 0)}/{len(rr)} | {q([r['rel_diff'] for r in rr])} | "
                 f"{sum(1 for r in rr if r['rel_diff'] > 0)}/{len(rr)} | {q([r['T_norm'] for r in rr])} |")
    e3 = R["e3"]
    L += ["", "## Э3. K = 2: метод против точного минимума", "",
          "| Набор | n | (E − E*)/|E*|, argmax | (E − E*)/|E*|, с опорными множествами | (E − E*)/|E*|, Ω_rel = Ω_ROI | "
          "Доля отличающихся вокселей | Проверка E* |", "|---|---|---|---|---|---|---|"]
    for ds in sorted({r["dataset"] for r in e3}):
        rr = [r for r in e3 if r["dataset"] == ds]
        L.append(f"| {ds} | {len(rr)} | {q([r['excess_argmax'] for r in rr])} | {q([r['excess_supports'] for r in rr])} | "
                 f"{q([r['excess_all'] for r in rr])} | {q([r['frac_diff_all'] for r in rr])} | "
                 f"{max(r['E_star_check_err'] for r in rr):.1e} |")
    e4 = R["e4"]
    if e4:
        L += ["", "## Э4. Сертификат стационарности (теорема 4.4)", "",
              "| Набор | Возмущение | Уровень | n | δ(P, P′) | Доля без сертификата | Сертификат верен | "
              "Изменено, тёплый старт | Изменения рядом с несертиф. | Изменено, холодный запуск |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for ds in sorted({r["dataset"] for r in e4}):
            for kind in ("noise", "shift"):
                for lev in sorted({r["level"] for r in e4 if r["perturbation"] == kind}):
                    rr = [r for r in e4 if r["dataset"] == ds and r["perturbation"] == kind and r["level"] == lev]
                    if not rr:
                        continue
                    L.append(f"| {ds} | {kind} | {lev} | {len(rr)} | {q([r['delta_P'] for r in rr])} | "
                             f"{q([r['frac_uncert'] for r in rr])} | {cnt(rr, 'cert_ok')} | "
                             f"{q([r['frac_changed_warm'] for r in rr])} | {q([r['warm_changes_near_uncert'] for r in rr])} | "
                             f"{q([r['frac_changed_cold'] for r in rr])} |")
    e4t = R["e4t"]
    if e4t:
        L += ["", "## Э4. Устойчивость траектории (теорема 4.3)", "",
              "| Набор | Множитель s/s_max | n | s_max | δ(P, P′) | Условия выполнены | Порядок совпал | "
              "Результат совпал | Нарушений теоремы | Доля изменённых вокселей |", "|---|---|---|---|---|---|---|---|---|---|"]
        for ds in sorted({r["dataset"] for r in e4t}):
            for mult in sorted({r["mult"] for r in e4t if "mult" in r}):
                rr = [r for r in e4t if r["dataset"] == ds and r.get("mult") == mult]
                L.append(f"| {ds} | {mult} | {len(rr)} | {q([r['s_max'] for r in rr])} | "
                         f"{q([r.get('delta_P') for r in rr])} | {cnt(rr, 'theorem_applies')} | "
                         f"{cnt(rr, 'same_order')} | {cnt(rr, 'same_output')} | "
                         f"{sum(1 for r in rr if r.get('violation'))} | {q([r.get('frac_changed') for r in rr])} |")
    e5 = R["e5"]
    L += ["", "## Э5. Детерминированность", "",
          f"Совпадение разметки при повторном запуске: {cnt(e5, 'same_labels')}; значения E_OG (побитово): "
          f"{cnt(e5, 'same_E')}; числа проходов: {cnt(e5, 'same_T')}.", ""]
    if errors:
        L += ["## Ошибки", ""] + [f"- {e['case']}: {e['error'].splitlines()[0]}" for e in errors]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def work(case, flags):
    try:
        return ex.run_case(case, flags)
    except Exception as e:  # noqa
        import traceback
        return {"case": case["id"], "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acdc", default=os.path.join(os.environ.get("OG_DATA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")), "ACDC"))
    ap.add_argument("--out", default="results7")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--max-cases", type=int, default=0, help="не больше N исследований ACDC (0 – все)")
    ap.add_argument("--e4-max-cases", type=int, default=40, help="исследований ACDC в Э4")
    ap.add_argument("--quick", action="store_true", help="проверка установки: 4 фантома")
    a = ap.parse_args()
    print(f"Скрипт: {os.path.abspath(__file__)} (версия {VERSION})")
    cases = []
    ph = dt.list_phantoms(seeds=(0,) if a.quick else (0, 1, 2))
    if a.quick:
        ph = [c for c in ph if c["id"] in ("heart4_iso_0", "chain5_tri_0", "kidney4_iso_0", "layers6_tri_0")]
    cases += [(c, {"e3": c["kind"] == "heart", "e4": c["seed"] == 0}) for c in ph]
    if a.acdc and not a.quick:
        root = os.path.expanduser(a.acdc)
        cl = dt.list_acdc(root)
        if not cl:
            print(f"[!] ACDC: исследования не найдены в {root}")
        cl = pick_even(cl, a.max_cases)
        e4 = {c["id"] for c in pick_even(cl, a.e4_max_cases)}
        cases += [(c, {"e3": True, "e4": c["id"] in e4}) for c in cl]
        print(f"ACDC: {len(cl)} объёмов, из них в Э4: {len(e4)}")
    os.makedirs(a.out, exist_ok=True)
    import numba, scipy
    info = {"date": datetime.now().isoformat(timespec="seconds"), "python": sys.version.split()[0],
            "platform": platform.platform(), "machine": platform.machine(), "numpy": np.__version__,
            "scipy": scipy.__version__, "numba": numba.__version__, "version": VERSION, "args": vars(a),
            "config": ex.CFG}
    with open(os.path.join(a.out, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    # компиляция numba в основном процессе (кэш используется рабочими процессами)
    print("Компиляция...", flush=True)
    work(dt.list_phantoms(seeds=(0,))[0], {"e3": False, "e4": False})
    R = {k: [] for k in ("e1", "e2", "e3", "e4", "e4t", "e5")}
    meta, errors = [], []
    t0 = time.time()
    print(f"Исследований: {len(cases)}; процессов: {a.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(work, c, fl): c for c, fl in cases}
        for n, fu in enumerate(as_completed(futs), 1):
            res = fu.result()
            if "error" in res:
                errors.append(res)
                print(f"[{n}/{len(cases)}] {res['case']}: ОШИБКА {res['error'].splitlines()[0]}", flush=True)
                continue
            for k in R:
                R[k] += res[k]
            meta.append(res["meta"])
            el = time.time() - t0
            print(f"[{n}/{len(cases)}] {res['case']}: {res['time']:.1f} с; осталось ~"
                  f"{el / n * (len(cases) - n) / 60:.1f} мин", flush=True)
    key = lambda r: (r.get("dataset", ""), r.get("case", ""))  # noqa: E731
    names = {"e1": "e1_convergence.csv", "e2": "e2_normalized_rule.csv", "e3": "e3_k2_exact.csv",
             "e4": "e4_certificate.csv", "e4t": "e4_trajectory.csv", "e5": "e5_determinism.csv"}
    for k, fn in names.items():
        write_csv(os.path.join(a.out, fn), sorted(R[k], key=key))
    write_csv(os.path.join(a.out, "cases.csv"), sorted(meta, key=key))
    if errors:
        with open(os.path.join(a.out, "errors.txt"), "w", encoding="utf-8") as f:
            for e in errors:
                f.write(f"== {e['case']}\n{e['error']}\n")
    summary(a.out, R, meta, errors, info)
    print(f"Готово за {(time.time() - t0) / 60:.1f} мин. Итоги: {os.path.join(a.out, 'summary.md')}")


if __name__ == "__main__":
    main()
