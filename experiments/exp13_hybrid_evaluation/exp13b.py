"""og_exp13b - досчёт к статье 11: гибрид ансамбля ЭL с запасным начальным приближением (сеть + наибольшая
компонента) и с жёсткой связностью классов; сравнение с постобработкой «наибольшая компонента».
Запуск: python3 exp13b.py (около 1 ч). Результаты - results13b/."""
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import core13b
sys.modules["core13"] = core13b
import data11 as Dd
import exp13 as E
import hyb11 as Hb
import run11

HERE = os.path.dirname(os.path.abspath(__file__))
VARS = (("net", "сеть"), ("lcc", "сеть + наибольшая компонента"), ("hyb", "гибрид (с запасным приближением)"),
        ("hyb_lcc", "гибрид + наибольшая компонента"), ("hyb_cc", "гибрид с жёсткой связностью"))


def summary():
    R = E.rows(os.path.join(E.OUT, "eval_L.csv"))
    L = ["# og_exp13b – гибрид с запасным приближением и жёсткой связностью (ансамбль ЭL)", "",
         "«Нарушения» – жёсткие ограничения графа; «лишние компоненты» – более одной 26-компоненты у какого-либо класса.", "",
         "| Данные | n | Вариант | Dice | Dice ЛЖ / МЛЖ / ПЖ | HD95 ЛЖ / МЛЖ / ПЖ, мм (медиана) | HD95 ЛЖ / МЛЖ / ПЖ, мм (среднее) | Нарушения | Лишние компоненты |",
         "|---|---|---|---|---|---|---|---|---|"]
    for gname, G in E.groups_of(R):
        for v, lab in VARS:
            dm = E.dice_mean(G, v)
            L.append(f"| {gname} | {len(G)} | {lab} | {E.fmt(np.nanmean(dm))} ± {E.fmt(np.nanstd(dm))} | "
                     + " / ".join(E.fmt(np.nanmean(E.col(G, f'{v}_dice_{c}'))) for c in E.CLS) + " | "
                     + " / ".join(E.fmt(np.nanmedian(E.col(G, f'{v}_hd95_{c}')), 1) for c in E.CLS) + " | "
                     + " / ".join(E.fmt(np.nanmean(E.col(G, f'{v}_hd95_{c}')), 1) for c in E.CLS) + " | "
                     f"{E.fmt(E.viol(G, v).mean())} | {E.fmt(E.extra(G, v).mean())} |")
    L += ["", "## Парные сравнения с постобработкой «сеть + наибольшая компонента»", "",
          "| Данные | n | Вариант | ΔDice [95 % ДИ] | p (Уилкоксон) | Нарушения: вариант / пост. | p (Мак-Немар) |", "|---|---|---|---|---|---|---|"]
    for gname, G in E.groups_of(R):
        for v, lab in VARS[2:]:
            dd = E.dice_mean(G, v) - E.dice_mean(G, "lcc")
            mu, lo, hi = E.boot(dd)
            a, b = E.viol(G, v), E.viol(G, "lcc")
            L.append(f"| {gname} | {len(G)} | {lab} | {E.fmt(mu, 4)} [{E.fmt(lo, 4)}; {E.fmt(hi, 4)}] | {E.fmt(E.wil(dd), 4)} | "
                     f"{E.fmt(a.mean())} / {E.fmt(b.mean())} | {E.fmt(E.mcn(a, b)[2], 4)} |")
    ctl = [r for r in R if r["part"] == "control"]
    fb = [r for r in ctl if r.get("hyb_init_ok") == "0"]
    L += ["", f"Кадров контроля без начального приближения подраздела 4.1.2: {len(fb)}; из них запасное приближение "
          f"использовано в {sum(r.get('fb_src') == 'lcc' for r in fb)}: " + ", ".join(f"{r['id']} ({r.get('fb_src')})" for r in fb) + ".",
          f"Старт жёсткой связности допустим в {sum(r.get('cc_start_ok') == '1' for r in ctl)} из {len(ctl)} кадров; "
          f"стационарность – в {sum(r.get('cc_stationary') == '1' for r in ctl)}."]
    with open(os.path.join(E.OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--acdc", default=run11.DEF_ACDC)
    ap.add_argument("--mms", default=run11.DEF_MMS)
    ap.add_argument("--res11", default=os.path.join(HERE, "results11"))
    ap.add_argument("--out", default=os.path.join(HERE, "results13b"))
    ap.add_argument("--rv", default=os.path.join(HERE, "results13", "ref_vol.json"))
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    E.OUT = a.out
    run11.OUT = a.out
    os.makedirs(a.out, exist_ok=True)
    if a.summary_only:
        summary(); return
    cfg = json.loads(json.dumps(run11.FULL))
    setup = json.load(open(os.path.join(a.res11, "setup.json"), encoding="utf-8"))
    src = json.load(open(os.path.join(a.res11, "s3_source.json"), encoding="utf-8"))
    rv = json.load(open(a.rv, encoding="utf-8")) if os.path.exists(a.rv) else None
    acdc, mms = Dd.acdc_cases(a.acdc), Dd.mms_cases(a.mms)
    cal_p, ctl_p = set(setup["acdc_calib"]), set(setup["acdc_control"])
    groups = {("ACDC", "control"): [c for c in acdc if c["patient"] in ctl_p]}
    for v, (ca, ct) in setup["mms_split"].items():
        groups[(v, "control")] = [c for c in mms if c["vendor"] == v and c["patient"] in set(ct)]
    if a.quick:
        groups = {k: v[:2] for k, v in groups.items()}
    if rv is None:
        tr = set(setup["train_patients"])
        rv = E.ref_vol([c for c in acdc if c["patient"] in tr])
    import torch
    import net11
    dev = net11.device_auto(a.device)
    t0 = time.time()
    Hb.warmup()
    nets = [net11.load_member(os.path.join(a.res11, "models", f"member{s}.pt"), cfg["net"]["base"]).to(dev)
            for s in range(1, cfg["net"]["n_mc"] + 1)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        E.evaluate("L", nets, dev, cfg, src, rv, groups, pool, a.workers)
    summary()
    run11.log(f"Готово за {(time.time() - t0) / 60:.0f} мин; результаты - {a.out}")


if __name__ == "__main__":
    main()
