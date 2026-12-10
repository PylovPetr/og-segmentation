"""og_exp13 - досчёт к статье 11 (разделы 5.3, 5.4): вклад обучения через слой (5.20) и сравнение с постобработкой.

1. Ансамбль Э0: те же 5 U-Net, те же пациенты ACDC 001-100, сиды и параметры, но обучение без слоя (λ = 0,
   слой при обучении - тождественный: F_T(y) = P). Ансамбль ЭL - сети og_exp11, обученные через слой (λ = 0,4).
2. Для обоих ансамблей на калибровочной и контрольной выборках ACDC и контрольной M&Ms-1 - все варианты этапа S4
   og_exp11 (сеть, сеть + слой, сеть + алгоритм 4.1, гибрид) и постобработка «наибольшая компонента класса».
3. Перекалибровка интервалов объёма (замечание 5.1): множитель c_k по калибровочной выборке ACDC (конформная
   квантиль), покрытие на контроле.
4. Разбор кадров, где гибрид хуже сети.

Запуск: python3 exp13.py [--quick]; повторный запуск продолжает расчёт. Результаты - results13/.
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
from collections import deque

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from scipy.stats import binom, wilcoxon

import data11 as Dd
import hyb11 as Hb
import run11

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = None
CLS = ("LV", "MYO", "RV")
VARS = (("net", "сеть"), ("lcc", "сеть + наибольшая компонента"), ("layer", "сеть + слой (5.20)"),
        ("netogr", "сеть + алгоритм 4.1"), ("hyb", "гибрид"))


def log(msg):
    run11.log(msg)


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_row(path, r):
    new = not os.path.exists(path)
    keys = list(r.keys())
    if not new:
        with open(path, encoding="utf-8") as f:
            keys = next(csv.reader(f))
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})


# ------------------------------------------------------------------ расчёт

def train_m0(cfg, train_cases, dev):
    run11.OUT = os.path.join(OUT, "m0")
    os.makedirs(os.path.join(run11.OUT, "models"), exist_ok=True)
    c = dict(cfg)
    c["net"] = dict(cfg["net"], learn_lam=False, lam_layer=0.0)
    log("Э0: обучение без слоя (λ = 0)")
    run11.stage_train(c, train_cases, dev)
    run11.OUT = OUT


def ref_vol(train_cases):
    p = os.path.join(OUT, "ref_vol.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    vols = {c: [] for c in CLS}
    for cs in train_cases:
        V = Dd.load(cs)
        if V is None:
            continue
        for k, c in ((1, "LV"), (2, "MYO"), (3, "RV")):
            vols[c].append(Dd.volume_ml(V["gt"], k, V["spacing"]))
    rv = {c: [float(np.mean(x)), float(np.std(x) + 1e-6)] for c, x in vols.items()}
    json.dump(rv, open(p, "w", encoding="utf-8"))
    return rv


def evaluate(tag, nets, dev, cfg, src, rv, groups, pool, nw):
    import core13
    path = os.path.join(OUT, f"eval_{tag}.csv")
    done = {r["id"] for r in rows(path)}
    th = np.array(src["theta_src"])
    model = run11.Model(nets, dev, cfg["net"], cfg["net"]["lam_layer"], src["T_kal"])
    tot = sum(len(g) for g in groups.values())
    cnt = [len(done)]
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
                     "u_net": f["Pbar"].argmax(0).astype(np.int16), "u_layer": f["ybar"].argmax(0).astype(np.int16),
                     "Pbar_full": f["Pbar"], "lb_sweeps": cfg["lb_sweeps"], "thr": cfg["thr"], "ref_vol": rv}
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
        append_row(path, r)
        if cnt[0] % 20 == 0:
            log(f"  {tag}: {cnt[0]}/{tot} кадров, {(time.time() - t0) / 60:.1f} мин")

    log(f"Оценка {tag}: кадров {tot}, готово {len(done)}")
    pend = deque()
    for it in items():
        pend.append(pool.apply_async(core13.task13, (it,)))
        while len(pend) >= 2 * nw:
            on(pend.popleft().get())
    while pend:
        on(pend.popleft().get())


# ------------------------------------------------------------------ статистика

def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:.{d}f}".replace(".", ",")


def boot(x, n=2000, seed=2026):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def wil(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x != 0)]
    return float(wilcoxon(x).pvalue) if len(x) >= 5 else float("nan")


def mcn(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = 1.0 if n01 + n10 == 0 else float(min(1.0, 2 * binom.cdf(min(n01, n10), n01 + n10, 0.5)))
    return n01, n10, p


def col(R, key):
    return np.array([fnum(r.get(key)) for r in R], float)


def dice_mean(R, v):
    return np.nanmean(np.stack([col(R, f"{v}_dice_{c}") for c in CLS]), 0)


def viol(R, v):
    return col(R, f"{v}_n_viol") > 0


def extra(R, v):
    return np.stack([col(R, f"{v}_ncc_{c}") > 1 for c in CLS]).any(0)


def ece(R, tag):
    n = c = a = None
    for r in R:
        if not r.get(f"ece_{tag}_n"):
            continue
        nn, cc, aa = (np.array(json.loads(r[f"ece_{tag}_{s}"]), float) for s in "nca")
        n = nn if n is None else n + nn
        c = cc if c is None else c + cc
        a = aa if a is None else a + aa
    if n is None or n.sum() == 0:
        return float("nan")
    return float(np.abs(a - c).sum() / n.sum())


def groups_of(R):
    g = [("ACDC, контроль", [r for r in R if r["dataset"] == "ACDC" and r["part"] == "control"])]
    vend = sorted({r["vendor"] for r in R if r["dataset"] != "ACDC"})
    for v in vend:
        g.append((v + ", контроль", [r for r in R if r["vendor"] == v and r["part"] == "control"]))
    g.append(("M&Ms-1, все, контроль", [r for r in R if r["dataset"] != "ACDC" and r["part"] == "control"]))
    return [x for x in g if x[1]]


def summary(cfg):
    EL, E0 = rows(os.path.join(OUT, "eval_L.csv")), rows(os.path.join(OUT, "eval_0.csv"))
    L = ["# og_exp13 – досчёт к статье 11 (разделы 5.3, 5.4)", "",
         "ЭL – ансамбль og_exp11, обученный через слой (5.20), λ = 0,4; Э0 – тот же ансамбль (сиды, пациенты ACDC 001–100, "
         "параметры), обученный без слоя (λ = 0). На выводе у обоих одинаковы слой (λ = 0,4), θ_д источника и алгоритм 4.1. "
         "«Нарушение» – нарушение жёстких ограничений графа (наличие классов, раздельность ЛЖ – ПЖ, смежность миокарда "
         "с ЛЖ и ПЖ); «лишние компоненты» – более одной 26-компоненты хотя бы у одного класса.", ""]
    for name, E in (("ЭL (обучение через слой)", EL), ("Э0 (обучение без слоя)", E0)):
        if not E:
            continue
        L += [f"## {name}: точность и ограничения", "",
              "| Данные | n | Вариант | Dice | Dice ЛЖ / МЛЖ / ПЖ | HD95 ЛЖ / МЛЖ / ПЖ, мм (медиана) | Нарушения | Лишние компоненты | Контакт ЛЖ – ПЖ |",
              "|---|---|---|---|---|---|---|---|---|"]
        for gname, R in groups_of(E):
            for v, lab in VARS:
                if f"{v}_dice_LV" not in R[0]:
                    continue
                dm = dice_mean(R, v)
                pair = col(R, f"{v}_pair") if f"{v}_pair" in R[0] else None
                L.append(f"| {gname} | {len(R)} | {lab} | {fmt(np.nanmean(dm))} ± {fmt(np.nanstd(dm))} | "
                         + " / ".join(fmt(np.nanmean(col(R, f'{v}_dice_{c}'))) for c in CLS) + " | "
                         + " / ".join(fmt(np.nanmedian(col(R, f'{v}_hd95_{c}')), 1) for c in CLS) + " | "
                         f"{fmt(viol(R, v).mean())} | {fmt(extra(R, v).mean())} | "
                         f"{fmt(np.nanmean(pair > 0)) if pair is not None else '–'} |")
        L.append("")
    if EL and E0:
        b0 = {r["id"]: r for r in E0}
        P = [(r, b0[r["id"]]) for r in EL if r["id"] in b0]
        L += ["## Вклад обучения через слой: ЭL − Э0 (парные кадры)", "",
              "| Данные | n | Вариант | ΔDice [95 % ДИ] | p (Уилкоксон) | Нарушения ЭL / Э0 | p (Мак-Немар) | Лишние компоненты ЭL / Э0 | p (Мак-Немар) | ECE ȳ ЭL / Э0 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for gname, R in groups_of([a for a, _ in P]):
            ids = {r["id"] for r in R}
            A = [a for a, _ in P if a["id"] in ids]
            B = [b for a, b in P if a["id"] in ids]
            for v, lab in (("net", "сеть"), ("layer", "сеть + слой"), ("hyb", "гибрид")):
                dd = dice_mean(A, v) - dice_mean(B, v)
                mu, lo, hi = boot(dd)
                va, vb = viol(A, v), viol(B, v)
                xa, xb = extra(A, v), extra(B, v)
                e = f"{fmt(ece(A, 'ybar'), 4)} / {fmt(ece(B, 'ybar'), 4)}" if v == "layer" else "–"
                L.append(f"| {gname} | {len(A)} | {lab} | {fmt(mu, 4)} [{fmt(lo, 4)}; {fmt(hi, 4)}] | {fmt(wil(dd), 4)} | "
                         f"{fmt(va.mean())} / {fmt(vb.mean())} | {fmt(mcn(va, vb)[2], 4)} | "
                         f"{fmt(xa.mean())} / {fmt(xb.mean())} | {fmt(mcn(xa, xb)[2], 4)} | {e} |")
        L.append("")
    for name, E in (("ЭL", EL), ("Э0", E0)):
        if not E:
            continue
        L += [f"## Гибрид против постобработки «наибольшая компонента», {name} (парные кадры)", "",
              "| Данные | n | ΔDice (гибрид − пост.) [95 % ДИ] | p | ΔHD95 ЛЖ / МЛЖ / ПЖ, мм (среднее) | Нарушения: гибрид / пост. | p (Мак-Немар) | Лишние компоненты: гибрид / пост. |",
              "|---|---|---|---|---|---|---|---|"]
        for gname, R in groups_of(E):
            R = [r for r in R if r.get("hyb_dice_LV")]
            if not R:
                continue
            dd = dice_mean(R, "hyb") - dice_mean(R, "lcc")
            mu, lo, hi = boot(dd)
            dh = " / ".join(fmt(np.nanmean(col(R, f"hyb_hd95_{c}") - col(R, f"lcc_hd95_{c}")), 2) for c in CLS)
            va, vb = viol(R, "hyb"), viol(R, "lcc")
            L.append(f"| {gname} | {len(R)} | {fmt(mu, 4)} [{fmt(lo, 4)}; {fmt(hi, 4)}] | {fmt(wil(dd), 4)} | {dh} | "
                     f"{fmt(va.mean())} / {fmt(vb.mean())} | {fmt(mcn(va, vb)[2], 4)} | {fmt(extra(R, 'hyb').mean())} / {fmt(extra(R, 'lcc').mean())} |")
        L.append("")
    # интервалы объёма
    for name, E in (("ЭL", EL), ("Э0", E0)):
        cal = [r for r in E if r["dataset"] == "ACDC" and r["part"] == "calib" and r.get("cov_tot_LV") not in (None, "")]
        if not cal:
            continue
        L += [f"## Интервалы объёма (замечание 5.1), {name}: перекалибровка по калибровочной выборке ACDC", "",
              "Множитель c_k – конформная квантиль |V − V^эт| / σ_V по калибровочной выборке ACDC (уровень ⌈(n + 1)·0,95⌉ / n); "
              "интервал V ± 1,96·c_k·σ_V. Разметка цели не используется.", ""]
        ck = {}
        for c in CLS:
            z = np.abs(col(cal, f"V_{c}") - col(cal, f"Vgt_{c}")) / np.sqrt(col(cal, f"sV_ens_{c}") ** 2 + col(cal, f"sV_fld_{c}") ** 2)
            z = np.sort(z[np.isfinite(z)])
            n = len(z)
            q = z[min(n - 1, int(math.ceil((n + 1) * 0.95)) - 1)] if n else float("nan")
            ck[c] = max(q / 1.96, 1.0) if math.isfinite(q) else float("nan")
        L.append("Множители: " + "; ".join(f"{c} {fmt(ck[c], 2)}" for c in CLS) + f" (n = {len(cal)}).")
        L += ["", "| Данные | n | Класс | Покрытие до | Покрытие после | Полуширина после, мл (медиана) |", "|---|---|---|---|---|---|"]
        for gname, R in groups_of(E):
            R = [r for r in R if r.get("cov_tot_LV") not in (None, "")]
            for c in CLS:
                s = np.sqrt(col(R, f"sV_ens_{c}") ** 2 + col(R, f"sV_fld_{c}") ** 2)
                err = np.abs(col(R, f"V_{c}") - col(R, f"Vgt_{c}"))
                L.append(f"| {gname} | {len(R)} | {c} | {fmt(np.nanmean(err <= 1.96 * s))} | {fmt(np.nanmean(err <= 1.96 * ck[c] * s))} | "
                         f"{fmt(np.nanmedian(1.96 * ck[c] * s), 1)} |")
        L.append("")
    # кадры, где гибрид хуже сети
    if EL:
        bad = [r for r in EL if r["part"] == "control" and r.get("hyb_dice_LV") and
               (dice_mean([r], "hyb")[0] - dice_mean([r], "net")[0] < -0.02 or fnum(r.get("hyb_n_viol")) > 0)]
        L += ["## ЭL: кадры контроля, где гибрид хуже сети по Dice более чем на 0,02 или нарушает ограничения", "",
              "| Кадр | Производитель | Dice сеть / гибрид | Нарушения сеть / гибрид | Начальное приближение | Стационарность | Лишние компоненты сети ЛЖ / МЛЖ / ПЖ |",
              "|---|---|---|---|---|---|---|"]
        for r in sorted(bad, key=lambda r: dice_mean([r], "hyb")[0] - dice_mean([r], "net")[0]):
            L.append(f"| {r['id']} | {r['vendor']} | {fmt(dice_mean([r], 'net')[0])} / {fmt(dice_mean([r], 'hyb')[0])} | "
                     f"{r.get('net_n_viol')} / {r.get('hyb_n_viol')} | {'да' if r.get('hyb_init_ok') == '1' else 'нет'} | "
                     f"{'да' if r.get('hyb_stationary') == '1' else 'нет'} | {r.get('net_ncc_LV')} / {r.get('net_ncc_MYO')} / {r.get('net_ncc_RV')} |")
        L.append("")
    m0 = os.path.join(OUT, "m0", "models")
    hs = []
    for s in range(1, cfg["net"]["n_mc"] + 1):
        p = os.path.join(m0, f"member{s}.json")
        if os.path.exists(p):
            h = json.load(open(p, encoding="utf-8"))["hist"]
            hs.append(h[-1]["loss"])
    if hs:
        L += [f"Э0: потери на последней эпохе {', '.join(fmt(x, 4) for x in hs)}.", ""]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ------------------------------------------------------------------ главная

def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--acdc", default=run11.DEF_ACDC)
    ap.add_argument("--mms", default=run11.DEF_MMS)
    ap.add_argument("--res11", default=os.path.join(HERE, "results11"))
    ap.add_argument("--out", default=os.path.join(HERE, "results13"))
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    OUT = a.out
    run11.OUT = OUT
    os.makedirs(OUT, exist_ok=True)
    cfg = json.loads(json.dumps(run11.FULL))
    if a.quick:
        cfg["net"]["epochs"] = 1
    if a.summary_only:
        summary(cfg)
        return
    setup = json.load(open(os.path.join(a.res11, "setup.json"), encoding="utf-8"))
    src = json.load(open(os.path.join(a.res11, "s3_source.json"), encoding="utf-8"))
    mL = os.path.join(a.res11, "models")
    if not all(os.path.exists(os.path.join(mL, f"member{s}.pt")) for s in range(1, cfg["net"]["n_mc"] + 1)):
        sys.exit(f"Нет сетей ЭL в {mL}")
    acdc = Dd.acdc_cases(a.acdc)
    mms = Dd.mms_cases(a.mms)
    tr = set(setup["train_patients"])
    if a.quick:
        tr = set(sorted(tr)[:4])
    train_cases = [c for c in acdc if c["patient"] in tr]
    cal_p, ctl_p = set(setup["acdc_calib"]), set(setup["acdc_control"])
    groups = {("ACDC", "calib"): [c for c in acdc if c["patient"] in cal_p],
              ("ACDC", "control"): [c for c in acdc if c["patient"] in ctl_p]}
    for v, (ca, ct) in setup["mms_split"].items():
        groups[(v, "control")] = [c for c in mms if c["vendor"] == v and c["patient"] in set(ct)]
    if a.quick:
        groups = {k: v[:2] for k, v in groups.items()}
    log(f"og_exp13: обучение Э0 - {len(train_cases)} кадров; оценка - "
        + "; ".join(f"{k[0]} {k[1]} {len(v)}" for k, v in groups.items()))
    import torch
    import net11
    dev = net11.device_auto(a.device)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - a.workers))
    t0 = time.time()
    train_m0(cfg, train_cases, dev)
    rv = ref_vol(train_cases)
    Hb.warmup()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        for tag, mdir in (("L", mL), ("0", os.path.join(OUT, "m0", "models"))):
            nets = [net11.load_member(os.path.join(mdir, f"member{s}.pt"), cfg["net"]["base"]).to(dev)
                    for s in range(1, cfg["net"]["n_mc"] + 1)]
            evaluate(tag, nets, dev, cfg, src, rv, groups, pool, a.workers)
            summary(cfg)
    summary(cfg)
    json.dump({"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "device": str(dev),
               "workers": a.workers, "time_total_s": time.time() - t0}, open(os.path.join(OUT, "environment.json"), "w"))
    log(f"Готово за {(time.time() - t0) / 3600:.2f} ч; результаты - {OUT}")


if __name__ == "__main__":
    main()
