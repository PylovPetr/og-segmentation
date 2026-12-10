"""Запуск эксперимента статьи 9 (разделы 4.4–4.7).

  python run9.py --quick                  проверка установки (фантомы, около 5–10 мин)
  python run9.py                          все этапы с путями по умолчанию
  python run9.py --stages 12              только Э1, Э2
Пути по умолчанию: MM-WHS ct_train и KiTS21 data в $OG_DATA_ROOT.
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

VERSION = "2026-10-24a"
DATA_ROOT = os.environ.get("OG_DATA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
DEF_MMWHS = os.path.join(DATA_ROOT, "MMWHS", "ct_train")
DEF_KITS = os.path.join(DATA_ROOT, "KiTS21", "data")


def write_csv(path, rows):
    rows = [r for r in rows if r]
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


def _init_worker():
    import numba
    numba.set_num_threads(1)


def _job(kind, case, cfg, kw):
    import exp9 as ex
    try:
        if kind == "e12":
            return ex.exp12(case, cfg, kw["max_vox"]), None
        if kind == "e3":
            return ex.exp3(case, cfg, kw["max_vox"], kw["threads"]), None
        if kind == "e4":
            return ex.exp4(case, cfg, kw["max_vox"], kw["threads"]), None
        if kind == "e5":
            return ex.exp5(case, cfg, kw["max_vox"], kw["sweeps"], kw["sweeps"]), None
    except Exception:
        return None, f"{kind} {case['id']}\n" + traceback.format_exc()


def kits_cases(root, limit):
    """Исследования KiTS21 со снимками; по две области (почки) на исследование, загрузка - в рабочем процессе."""
    import og9_data as dio
    out = []
    for c in dio.list_kits(root)[:limit if limit else None]:
        for r in (0, 1):
            out.append({"dataset": "KITS", "id": f"{c['id']}_k{r + 1}", "kits": c, "sub": r})
    return out


def warmup(cfg):
    """Компиляция ядер numba до измерений времени."""
    import exp9 as ex
    t = time.time()
    c = {"dataset": "SYNTH", "id": "warm", "object": "heart", "n": 20, "noise": 0.12}
    ex.exp12(c, cfg, None)
    ex.exp3(c, cfg, None, [1, 2])
    ex.exp5(c, cfg, None, 3, 3, marks=(1,))
    c = {"dataset": "SYNTH", "id": "warm", "object": "kidney", "n": 20, "noise": 0.12}
    ex.exp12(c, cfg, None)
    return time.time() - t


def stat(rows, key, fmt=".3g"):
    a = []
    for r in rows:
        v = r.get(key)
        if isinstance(v, (bool, np.bool_)):
            v = float(v)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            a.append(v)
    if not a:
        return "–"
    a = np.array(a)
    return f"{np.median(a):{fmt}}; {a.mean():{fmt}} [{a.min():{fmt}}; {a.max():{fmt}}]"


def count(rows, key):
    a = [bool(r.get(key)) for r in rows if key in r]
    return f"{sum(a)}/{len(a)}" if a else "–"


def groups(rows):
    out = {}
    for r in rows:
        if not r:
            continue
        g = r["dataset"] if r["dataset"] != "SYNTH" else f"SYNTH {r['case'].rstrip('0123456789')}"
        out.setdefault(g, []).append(r)
    return out


def summary(path, res, info):
    L = [f"# Эксперимент статьи 9 (версия {VERSION})", "",
         f"Дата: {info['date']}; {info['machine']}; Python {info['python']}; numpy {info['numpy']}; numba {info['numba']}; "
         f"потоков numba: {info['threads']}", "",
         "Формат: медиана; среднее [минимум; максимум]. SL – алгоритм 4.1 на исходном уровне, ML – алгоритм 4.3.", ""]
    e12 = res.get("e12", [])
    if e12:
        L += ["## Данные", "", "| Группа | n | N_ROI | δ, мм (медиана) | Уровней | ΣN/N |", "|---|---|---|---|---|---|"]
        for g, rr in groups(e12).items():
            d = [np.median([r[k] for r in rr]) for k in ("d1", "d2", "d3")]
            L.append(f"| {g} | {len(rr)} | {stat(rr, 'N_ROI', '.0f')} | {d[0]:.2f} × {d[1]:.2f} × {d[2]:.2f} | "
                     f"{stat(rr, 'levels', '.0f')} | {stat(rr, 'sumN_over_N')} |")
        L += ["", "## Э1. Точность огрубления (теорема 4.7)", "",
              "| Группа | n | max |E^(n+1)(u) − E^(n)(pr u)|/|E| | Совпадение принадлежности L_A | Тип весов |", "|---|---|---|---|---|"]
        for g, rr in groups(e12).items():
            a = [r["e1_energy_relerr"] for r in rr if "e1_energy_relerr" in r]
            ag = [r.get("e1_LA_agree", "0/0").split("/") for r in rr]
            L.append(f"| {g} | {len(rr)} | {max(a) if a else float('nan'):.2g} | "
                     f"{sum(int(x[0]) for x in ag)}/{sum(int(x[1]) for x in ag)} | {rr[0].get('wdtype', '')} |")
        L += ["", "## Э2. Многоуровневая схема (теорема 4.8) против алгоритма 4.1", "",
              "| Группа | n | t SL, с | t ML, с | Ускорение SL/ML | Проходов SL | Проходов шага 4 ML | Доля полосы на уровне 0 | "
              "(E_ML − E_SL)/(E_SL − E_*), E_* = Σ min_k D | Доля различающихся вокселей | Цепочка (4.43) | ML ∈ L_A | Удвоений полосы |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g, rr in groups(e12).items():
            L.append(f"| {g} | {len(rr)} | {stat(rr, 'sl_time')} | {stat(rr, 'ml_time')} | {stat(rr, 'speedup_ml')} | "
                     f"{stat(rr, 'sl_passes', '.0f')} | {stat(rr, 'ml_final_passes', '.0f')} | {stat(rr, 'ml_L0_band_frac')} | "
                     f"{stat(rr, 'ml_vs_sl_relE')} | {stat(rr, 'ml_vs_sl_diff_frac')} | {count(rr, 'ml_E_chain_mono')} | "
                     f"{count(rr, 'ml_in_LA')} | {stat(rr, 'ml_expand', '.0f')} |")
        L += ["", "Проверки: начальное приближение SL в L_A – " + ", ".join(f"{g} {count(rr, 'sl_init_ok')}" for g, rr in groups(e12).items()),
              "; ML – " + ", ".join(f"{g} {count(rr, 'ml_init_ok')}" for g, rr in groups(e12).items()),
              "; SL ∈ L_A – " + ", ".join(f"{g} {count(rr, 'sl_in_LA')}" for g, rr in groups(e12).items()),
              f"; max ошибка отслеживания E_OG: SL {max([r.get('sl_dE_err', 0) for r in e12] or [0]):.2g}, "
              f"ML {max([r.get('ml_dE_err', 0) for r in e12] or [0]):.2g}; расхождение N_cc по счётчикам: "
              f"{sum(int(r.get('sl_ncc_mismatch', 0)) for r in e12)}.",
              "", "Справочно (поле P по эталону): Dice SL – " + ", ".join(f"{g} {stat(rr, 'sl_dice')}" for g, rr in groups(e12).items()),
              "; Dice ML – " + ", ".join(f"{g} {stat(rr, 'ml_dice')}" for g, rr in groups(e12).items()), ""]
    e3 = res.get("e3", [])
    if e3:
        th = info["threads_list"]
        L += ["## Э3. Параллельная схема (теорема 4.9)", "",
              "| Группа | n | Алгоритм 4.4 = алгоритм 4.1 с порядком по цветам | Одинаково при всех p | " +
              " | ".join(f"t(p={p}), с" for p in th) + " | " + " | ".join(f"Ускорение p={p}" for p in th[1:]) +
              f" | Доля фазы б) при p={th[-1]} | Доля вокселей в L_c | (E_цвет − E_приор)/E_приор |",
              "|---|---|---|---|" + "---|" * (2 * len(th) - 1) + "---|---|---|"]
        for g, rr in groups(e3).items():
            same = all(all(r.get(f"par{p}_same_as_color", False) for p in th) for r in rr if r.get("init_ok"))
            for r in rr:
                if r.get("init_ok"):
                    r["_rel_E"] = (r["color_E"] - r["prio_E"]) / abs(r["prio_E"])
                    r["_tb_frac"] = r[f"par{th[-1]}_tb"] / r[f"par{th[-1]}_time"]
            L.append(f"| {g} | {len(rr)} | {'да' if same else 'НЕТ'} | {count(rr, 'par_all_identical')} | " +
                     " | ".join(stat(rr, f"par{p}_time") for p in th) + " | " +
                     " | ".join(stat(rr, f"speedup_{p}") for p in th[1:]) +
                     f" | {stat(rr, '_tb_frac')} | {stat(rr, f'par{th[0]}_listed_frac')} | {stat(rr, '_rel_E')} |")
        L.append("")
    e4 = res.get("e4", [])
    if e4:
        L += ["## Э4. Масштабирование (утверждение 4.4, лемма 4.9)", "",
              "| Группа | N_ROI | Контрольный проход 4.1, мкс/воксель | То же 4.4 | Построение уровней, мкс/воксель | ΣN/N | "
              "t SL, с | t ML, с | Пиковая память, МБ |", "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted([r for r in e4 if r], key=lambda r: (r["dataset"], r["case"], r["N_ROI"])):
            L.append(f"| {r['dataset']} {r['case']} | {r['N_ROI']} | {r.get('pass_seq_us_per_vox', float('nan')):.3g} | "
                     f"{r.get('pass_par_us_per_vox', float('nan')):.3g} | {r.get('build_us_per_vox', float('nan')):.3g} | "
                     f"{r.get('sumN_over_N', float('nan')):.3g} | {r.get('sl_time', float('nan')):.3g} | "
                     f"{r.get('ml_time', float('nan')):.3g} | {r.get('peak_rss_mb', float('nan')):.0f} |")
        L.append("")
    e5 = res.get("e5", [])
    if e5:
        L += ["## Э5. Двойственные переменные грубого уровня (замечание 4.4)", "",
              "Доля зазора – (E_ref − E_lb)/(E_ref − E_*), E_ref – наибольшая нижняя граница обоих запусков, E_* = Σ min_k D (E_lb не ниже E_*); проходов до 1 % – до доли зазора 0,01; −1 – не достигнуто.", "",
              "| Группа | n | E_lb^(0)(pr p) ≤ E_lb^(1)(p) | Проходов до 1 % из p = 0 | Из pr p | Доля зазора после 50 проходов, p = 0 | Из pr p |",
              "|---|---|---|---|---|---|---|"]
        for g, rr in groups(e5).items():
            L.append(f"| {g} | {len(rr)} | {count(rr, 'ineq_ok')} | {stat(rr, 'zero_sweeps_to_1pct', '.0f')} | "
                     f"{stat(rr, 'warm_sweeps_to_1pct', '.0f')} | {stat(rr, 'zero_gapfrac_50')} | {stat(rr, 'warm_gapfrac_50')} |")
        L.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmwhs", default=DEF_MMWHS)
    ap.add_argument("--kits", default=DEF_KITS)
    ap.add_argument("--out", default="results9")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stages", default="12345")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-vox", type=int, default=1_000_000, help="предел числа вокселей области интереса (Э1, Э2, Э3)")
    ap.add_argument("--kits-cases", type=int, default=60)
    ap.add_argument("--e3-cases", type=int, default=3, help="число исследований MM-WHS и KiTS21 в Э3")
    ap.add_argument("--e4-cases", type=int, default=2)
    ap.add_argument("--e3-max-vox", type=int, default=300_000)
    ap.add_argument("--levels", type=int, default=3)
    args = ap.parse_args()

    import numba
    import og9_data as dio
    import og9_method as M
    cfg = dict(M.CFG)
    cfg["levels"] = args.levels
    os.makedirs(args.out, exist_ok=True)
    ncpu = os.cpu_count() or 4
    threads_list = [p for p in (1, 2, 4, 8) if p <= ncpu]
    info = {"version": VERSION, "date": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
            "numpy": np.__version__, "numba": numba.__version__, "machine": f"{platform.platform()} {platform.machine()}",
            "cpu_count": ncpu, "threads": numba.config.NUMBA_NUM_THREADS, "threads_list": threads_list,
            "cfg": cfg, "args": vars(args)}
    errors = []
    res = {}
    print("Компиляция ядер...", flush=True)
    info["warmup_s"] = warmup(cfg)

    if args.quick:
        mm, kc = [], []
        syn12 = [{"dataset": "SYNTH", "id": f"{o}{n}", "object": o, "n": n, "noise": 0.12}
                 for o in ("heart", "kidney") for n in (32, 48)]
        syn3 = syn12[:2]; syn4 = [dict(c) for c in syn12]; syn5 = syn12[:1]
    else:
        mm = dio.list_mmwhs(args.mmwhs) if os.path.isdir(args.mmwhs) else []
        print(f"MM-WHS: {len(mm)} исследований", flush=True)
        kc = kits_cases(args.kits, args.kits_cases) if os.path.isdir(args.kits) else []
        print(f"KiTS21: {len(kc) // 2} исследований со снимками", flush=True)
        info["kits_cases"] = sorted({c['kits']['id'] for c in kc})
        info["mmwhs_cases"] = [c['id'] for c in mm]
        syn12 = [{"dataset": "SYNTH", "id": f"{o}{n}", "object": o, "n": n, "noise": 0.12}
                 for o in ("heart", "kidney") for n in (64, 96)]
        syn3 = [c for c in syn12 if c["id"] in ("heart64", "kidney64")]
        syn4 = [{"dataset": "SYNTH", "id": f"{o}{n}", "object": o, "n": n, "noise": 0.12}
                for o in ("heart", "kidney") for n in (48, 64, 96, 128, 160)]
        syn5 = [{"dataset": "SYNTH", "id": f"{o}{n}", "object": o, "n": n, "noise": 0.12}
                for o in ("heart", "kidney") for n in (40, 56)]

    def pool_run(kind, cases, kw, workers):
        rows = []
        if workers <= 1:
            for c in cases:
                t = time.time()
                r, e = _job(kind, c, cfg, kw)
                print(f"  {kind} {c['id']}: {time.time() - t:.0f} с" + (" ОШИБКА" if e else ""), flush=True)
                rows.append(r)
                if e:
                    errors.append(e)
            return rows
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as exe:
            futs = {exe.submit(_job, kind, c, cfg, kw): c for c in cases}
            for f in as_completed(futs):
                r, e = f.result()
                print(f"  {kind} {futs[f]['id']}" + (" ОШИБКА" if e else ""), flush=True)
                rows.append(r)
                if e:
                    errors.append(e)
        return rows

    def save():
        for k, v in res.items():
            write_csv(os.path.join(args.out, f"exp{k}.csv"), v)
        summary(os.path.join(args.out, "summary.md"), res, info)
        with open(os.path.join(args.out, "environment.json"), "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1, default=str)
        if errors:
            with open(os.path.join(args.out, "errors.txt"), "w", encoding="utf-8") as f:
                f.write("\n\n".join(errors))

    t0 = time.time()
    if "1" in args.stages or "2" in args.stages:
        print("Э1, Э2...", flush=True)
        cases = mm + kc + syn12
        res["e12"] = pool_run("e12", cases, {"max_vox": args.max_vox}, args.workers)
        save()
    if "3" in args.stages:
        print("Э3 (без параллельных процессов)...", flush=True)
        cases = mm[:args.e3_cases] + kc[:args.e3_cases] + syn3
        res["e3"] = pool_run("e3", cases, {"max_vox": min(args.max_vox, args.e3_max_vox), "threads": threads_list}, 1)
        save()
    if "4" in args.stages:
        print("Э4 (без параллельных процессов)...", flush=True)
        rows = []
        for c in mm[:args.e4_cases]:
            for mv in (250_000, 500_000, 1_000_000, 2_000_000, 4_000_000):
                rows += pool_run("e4", [c], {"max_vox": mv, "threads": threads_list[-1]}, 1)
        rows += pool_run("e4", syn4, {"max_vox": None, "threads": threads_list[-1]}, 1)
        res["e4"] = rows
        save()
    if "5" in args.stages:
        print("Э5...", flush=True)
        cases = (syn5 + mm[:3] + kc[:4]) if not args.quick else syn5
        res["e5"] = pool_run("e5", cases, {"max_vox": 150_000, "sweeps": 200 if args.quick else 400}, args.workers)
        save()
    info["total_s"] = time.time() - t0
    save()
    print(f"Готово за {(time.time() - t0) / 60:.1f} мин. Результаты: {args.out}/summary.md", flush=True)


if __name__ == "__main__":
    main()
