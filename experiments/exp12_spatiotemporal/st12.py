"""og_exp12 - вычислительный эксперимент раздела 3.6 (пространственно-временная модель) на открытых 4D-данных
МРТ в режиме кино: ACDC (пациенты 101-150) и M&Ms-1 (контрольная часть по производителям).

Варианты: Н - ансамбль сетей og_exp11 (argmax P̄, справочный); Б - пофазная модель ((3.6) при λ_вр = 0,
утверждение 3.1): гибридная модель раздела 5.4 (поле ȳ, алгоритм 4.1) в каждой фазе; А - пространственно-
временная модель (3.5) с теми же полями и параметрами и временной составляющей (3.9)-(3.11).
Гипотеза 3.6.1 - доля исследований с нарушением временных ограничений (3.15)-(3.18), точный критерий
Мак-Немара (А против Б); гипотеза 3.6.2 - Dice, HD95 ЛЖ в фазах КД и КС, не хуже Б с границей δ.
Фазы КД, КС по (3.23) сравниваются с эталонными фазами наборов данных.

Запуск: python st12.py --describe | --quick | (полный расчёт без ключей). Повторный запуск продолжает расчёт.
"""
import argparse
import csv
import glob
import json
import math
import multiprocessing as mp
import os
import platform
import re
import sys
import time
import traceback
from collections import deque

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from scipy import ndimage as ndi
from scipy.stats import binom, wilcoxon

import data10 as d10
import data11 as Dd
import hyb11 as Hb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("OG_DATA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))
DEF_ACDC = os.path.join(DATA_ROOT, "ACDC")
DEF_MMS = os.path.join(DATA_ROOT, "MMS")
DEF_RES11 = os.path.join(HERE, "results11")
LV, MYO, RV = 1, 2, 3
CLS = ("LV", "MYO", "RV")

ST = {"closed": False, "sigma_phi": math.inf, "sigma_I_t": 0.2, "sigma_g_t": math.inf, "sigma_P_t": math.inf, "mu_U": 1.0, "topo_t": True,
      "a_forb_t": 2.0, "max_sweeps": 15,
      "lam_grid": [4.0, 16.0, 64.0, 256.0], "delta": 0.02,
      "psi": 0.25, "psi_grid": [0.10, 0.15, 0.20, 0.25, 0.30, 0.40],
      "psiM": 0.20, "psiM_grid": [0.10, 0.15, 0.20, 0.25, 0.30],
      "spike": 0.10, "n_boot": 2000, "alpha": 0.05, "seed": 2026,
      "n_calib": 20, "mms_per_vendor": 0}
QUICK = dict(ST, lam_grid=[4.0, 64.0], max_sweeps=4, n_calib=2, n_ctl_acdc=2, mms_per_vendor=1, n_boot=200)
NET = {"base": 16, "lam_layer": 0.4, "T": 1.0, "a_forb": 2.0, "sigma_I_layer": 0.1, "sigma_P_layer": 0.3,
       "mu_U": 1.0, "tol": 1e-4, "maxit": 60, "n_mc": 5}
OUT = None


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, default=float)
    os.replace(tmp, path)


def jload(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


# ------------------------------------------------------------------ перечень 4D-исследований

def _info_cfg(folder):
    r = {}
    p = os.path.join(folder, "Info.cfg")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="ignore"):
            if ":" in line:
                k, v = line.split(":", 1)
                r[k.strip()] = v.strip()
    return r


def list_acdc4d(root):
    out = []
    for p in sorted(glob.glob(os.path.join(root, "**", "*_4d.nii*"), recursive=True)):
        folder = os.path.dirname(p)
        pid = os.path.basename(p).split("_")[0]
        frames = []
        for g in sorted(glob.glob(os.path.join(folder, pid + "_frame*_gt.nii*"))):
            m = re.search(r"_frame(\d+)_gt", os.path.basename(g))
            if m:
                frames.append((int(m.group(1)) - 1, g))
        if len(frames) < 2:
            continue
        info = _info_cfg(folder)
        meta = {}
        for k in ("ED", "ES", "NbFrame", "Group"):
            if k in info:
                meta[k] = info[k]
        out.append({"dataset": "ACDC", "id": pid, "patient": pid, "image": p, "gt_frames": frames,
                    "vendor": "ACDC", "map": {3: LV, 2: MYO, 1: RV}, "meta": meta})
    return out


def _mms_phase_table(root):
    tab = {}
    for path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                rd = csv.DictReader(f)
                cols = rd.fieldnames or []
                icol = next((c for c in cols if c.lower().replace(" ", "") in ("externalcode", "subjectcode", "code")), None)
                if icol and "ED" in cols and "ES" in cols:
                    for r in rd:
                        try:
                            tab[str(r[icol]).strip()] = {"ED": int(float(r["ED"])), "ES": int(float(r["ES"]))}
                        except (TypeError, ValueError):
                            pass
        except Exception:
            continue
    return tab


def list_mms4d(root):
    vend = d10._read_vendor_table(root)
    ph = _mms_phase_table(root)
    out = []
    for p in sorted(glob.glob(os.path.join(root, "**", "*_sa.nii*"), recursive=True)):
        if "_gt" in os.path.basename(p):
            continue
        stem = p[: p.rfind("_sa.nii")] + "_sa"
        gt = next((stem + e for e in ("_gt.nii.gz", "_gt.nii") if os.path.exists(stem + e)), None)
        if gt is None:
            continue
        code = os.path.basename(stem).split("_")[0]
        v = vend.get(code, vend.get(code.lstrip("0"), "unknown"))
        out.append({"dataset": "MMS", "id": code, "patient": code, "image": p, "gt4d": gt,
                    "vendor": "M&Ms-1 " + v, "map": {1: LV, 2: MYO, 3: RV}, "meta": ph.get(code, {})})
    return out


# ------------------------------------------------------------------ загрузка и предобработка

def load4d(c):
    """I (CROP, CROP, Z, S) - исходная интенсивность; эталонные кадры [(t, gt)]; шаги (SP, SP, dz).
    Предобработка - как в og_exp11 (data11.load) для каждой фазы."""
    import nibabel as nib
    img = nib.load(c["image"])
    I = np.asarray(img.dataobj, dtype=np.float32)
    if I.ndim != 4 or I.shape[3] < 3:
        return None
    zo = [float(z) for z in img.header.get_zooms()[:3]]
    if c["dataset"] == "ACDC":
        raw = [(t, np.rint(np.asarray(nib.load(g).dataobj)).astype(np.int16)) for t, g in c["gt_frames"]]
    else:
        G = np.rint(np.asarray(nib.load(c["gt4d"]).dataobj)).astype(np.int16)
        raw = [(t, G[..., t]) for t in range(G.shape[3]) if (G[..., t] > 0).any()]
    frames = []
    for t, G in raw:
        if t >= I.shape[3] or G.shape != I.shape[:3]:
            continue
        L = np.zeros(G.shape, np.int16)
        for s_, d_ in c["map"].items():
            L[G == s_] = d_
        if not ((L == LV).any() and (L == MYO).any() and (L == RV).any()):
            continue
        frames.append((t, L))
    if len(frames) < 2:
        return None
    f = (zo[0] / Dd.SP, zo[1] / Dd.SP)
    I = ndi.zoom(I, (f[0], f[1], 1.0, 1.0), order=1)
    I = Dd._crop_pad(I, float(I.min()))
    fr = []
    for t, L in frames:
        L = ndi.zoom(L, (f[0], f[1], 1.0), order=0)
        fr.append((t, Dd._crop_pad(L, 0).astype(np.int64)))
    vols = [(int((L == LV).sum()), t, L) for t, L in fr]
    vols.sort(key=lambda x: (-x[0], x[1]))
    ed, es = vols[0], vols[-1]
    return {"I": I, "frames": [("ED", ed[1], ed[2]), ("ES", es[1], es[2])], "spacing": (Dd.SP, Dd.SP, zo[2]),
            "ref": {"ED": ed[1], "ES": es[1]}}


def ref_meta(c, S, ref):
    """Фазы КД, КС из Info.cfg (ACDC, номера с 1) и таблицы M&Ms (номера с 0) - для сверки с эталонными кадрами."""
    m = c["meta"]
    r = {}
    try:
        if c["dataset"] == "ACDC" and "ED" in m:
            r = {"ED": int(m["ED"]) - 1, "ES": int(m["ES"]) - 1}
        elif "ED" in m:
            r = {"ED": int(m["ED"]), "ES": int(m["ES"])}
    except (TypeError, ValueError):
        r = {}
    if r:
        r["agree"] = int(r["ED"] == ref["ED"] and r["ES"] == ref["ES"])
    if "Group" in m:
        r["group_dx"] = m["Group"]
    if "NbFrame" in m:
        r["NbFrame"] = m["NbFrame"]
    return r


# ------------------------------------------------------------------ сети og_exp11 и поля

class Fields:
    def __init__(self, models_dir, dev_name):
        import torch
        import net11
        self.torch, self.net11 = torch, net11
        self.dev = net11.device_auto(dev_name)
        self.nets = [net11.load_member(os.path.join(models_dir, f"member{s}.pt"), NET["base"]).to(self.dev)
                     for s in range(1, NET["n_mc"] + 1)]

    def study(self, I, qlo, qhi):
        """Нормировка θ_н по всему исследованию; ȳ (K, X, Y, Z, S) и argmax P̄ (X, Y, Z, S)."""
        lo, hi = np.percentile(I, [qlo, qhi])
        if hi <= lo:
            hi = lo + 1.0
        In = np.clip((I - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
        S = In.shape[3]
        yb, un = [], []
        for s in range(S):
            f = self.net11.hybrid_fields(self.nets, In[..., s], self.dev, NET, NET["lam_layer"], want_members=False)
            yb.append(f["ybar"].astype(np.float32))
            un.append(f["Pbar"].argmax(0).astype(np.uint8))
        return In, np.stack(yb, -1), np.stack(un, -1)


def union_roi(yb):
    lo, hi = None, None
    for s in range(yb.shape[-1]):
        r = Hb.roi_from(yb[..., s])
        if r is None:
            continue
        a = np.array([x.start for x in r]); b = np.array([x.stop for x in r])
        lo = a if lo is None else np.minimum(lo, a)
        hi = b if hi is None else np.maximum(hi, b)
    if lo is None:
        return None
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


# ------------------------------------------------------------------ параллельное выполнение

def run_pool(pool, items, maxpend, on_result):
    import stcore12
    pend = deque()
    for it in items:
        while len(pend) >= maxpend:
            on_result(pend.popleft().get())
        pend.append(pool.apply_async(stcore12.task_study, (it,)))
    while pend:
        on_result(pend.popleft().get())


def study_items(cases, group, fields, theta, cfg, lam_t, done, tag):
    for i, c in enumerate(cases):
        if c["id"] in done:
            continue
        t0 = time.time()
        try:
            V = load4d(c)
        except Exception:
            log(f"  {c['id']}: ошибка чтения\n{traceback.format_exc()}")
            continue
        if V is None:
            log(f"  {c['id']}: пропущено (нет 4D-серии или двух размеченных кадров)")
            continue
        In, yb, un = fields.study(V["I"], theta[0], theta[1])
        roi = union_roi(yb)
        if roi is None:
            log(f"  {c['id']}: пустая область интереса")
            continue
        S = In.shape[3]
        d = {"id": c["id"], "dataset": c["dataset"], "vendor": c["vendor"], "patient": c["patient"], "group": group,
             "cfg": cfg, "lam_t": lam_t, "theta": tuple(theta[2:]), "spacing": V["spacing"], "roi": roi,
             "shape": In.shape[:3], "In": In[roi + (slice(None),)], "P": yb[(slice(None),) + roi + (slice(None),)],
             "u_net": un, "frames": V["frames"], "ref": V["ref"], "ref_meta": ref_meta(c, S, V["ref"])}
        log(f"  {tag} {i + 1}/{len(cases)} {c['id']}: S = {S}, Ω_ROI {tuple(x.stop - x.start for x in roi)}, "
            f"поля {time.time() - t0:.0f} с")
        yield d


def process(pool, nw, cases, group, fields, theta, cfg, lam_t, tag):
    sdir = os.path.join(OUT, "studies", group)
    os.makedirs(sdir, exist_ok=True)
    done = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(sdir, "*.json"))}
    todo = [c for c in cases if c["id"] not in done]
    log(f"{tag}: {len(cases)} исследований, готово {len(cases) - len(todo)}")

    def on_result(r):
        if "error" in r:
            log(f"  ОШИБКА {r.get('id')}:\n{r['error']}")
            with open(os.path.join(OUT, "errors.txt"), "a", encoding="utf-8") as f:
                f.write(f"{group} {r.get('id')}\n{r['error']}\n")
            return
        jdump(r, os.path.join(sdir, f"{r['id']}.json"))
        a = [k for k in r if k.startswith("A")]
        msg = f"  готово {r['id']}: {r.get('time', 0):.0f} с"
        if "fail" in r:
            msg += f"; {r['fail']}"
        for k in a:
            msg += f"; {k}: проходов {r[k]['sweeps']}, изменено {100 * r[k]['changed_vox_frac']:.2f} % вокселей"
        log(msg)

    run_pool(pool, study_items(todo, group, fields, theta, cfg, lam_t, done, tag), nw + 1, on_result)
    return [jload(os.path.join(sdir, f"{c['id']}.json")) for c in cases
            if os.path.exists(os.path.join(sdir, f"{c['id']}.json"))]


# ------------------------------------------------------------------ показатели исследования

def measures(r, key, cfg, psi=None, psiM=None):
    """Нарушения (3.15)-(3.18), скачки кривых, фазы (3.23), ФВ для варианта key."""
    psi = cfg["psi"] if psi is None else psi
    psiM = cfg["psiM"] if psiM is None else psiM
    v = r[key]
    n = np.array(v["n"], float)                     # (3, S): ЛЖ, миокард ЛЖ, ПЖ
    S = n.shape[1]
    edges = [tuple(e) for e in r["edges"]]
    topo = np.array(v["topo"])
    m = {}
    m["topo"] = int(sum(int((topo[a] != topo[b]).any()) for a, b in edges))
    for j, nm in enumerate(("cc", "cav", "tun")):
        m["topo_" + nm] = int(sum(int((topo[a, j::3] != topo[b, j::3]).any()) for a, b in edges))
    m["forb"] = int(sum(v["forb"]))
    vv = 0
    for j in (0, 2):
        for a, b in edges:
            if abs(n[j, a] - n[j, b]) > psi * max(n[j, a], n[j, b]):
                vv += 1
    m["vol"] = vv
    nS = n[1].sum()
    m["myo"] = int(sum(abs(S * n[1, s] - nS) > psiM * nS for s in range(S)))
    sp = 0
    for j in (0, 2):
        mu = n[j].mean()
        for s in range(S):
            nb = [t for a, b in edges for t in ((b,) if a == s else (a,) if b == s else ())]
            if len(nb) < 2:
                continue
            d = [n[j, s] - n[j, t] for t in nb]
            if (all(x > cfg["spike"] * mu for x in d) or all(x < -cfg["spike"] * mu for x in d)):
                sp += 1
    m["spike"] = sp
    m["any"] = int(m["topo"] > 0 or m["forb"] > 0 or m["vol"] > 0 or m["myo"] > 0)
    m["any_nt"] = int(m["topo_cc"] > 0 or m["topo_cav"] > 0 or m["forb"] > 0 or m["vol"] > 0 or m["myo"] > 0)
    ed, es = int(np.argmax(n[0])), int(np.argmin(n[0]))           # (3.23)
    cyc = lambda x, y: min(abs(x - y), S - abs(x - y))
    m["dED"], m["dES"] = cyc(ed, r["ref"]["ED"]), cyc(es, r["ref"]["ES"])
    gED, gES = r["gt_n"]["ED"][0], r["gt_n"]["ES"][0]
    ef_gt = 1 - gES / gED if gED else float("nan")
    ef_ref = 1 - n[0, r["ref"]["ES"]] / n[0, r["ref"]["ED"]] if n[0, r["ref"]["ED"]] else float("nan")
    ef_auto = 1 - n[0, es] / n[0, ed] if n[0, ed] else float("nan")
    m["ef_gt"], m["ef_err_ref"], m["ef_err_auto"] = ef_gt, abs(ef_ref - ef_gt), abs(ef_auto - ef_gt)
    return m


# ------------------------------------------------------------------ статистика

def mcnemar(x_a, x_b):
    """Точный двусторонний критерий Мак-Немара по парам бинарных признаков (1 - нарушение)."""
    x_a, x_b = np.asarray(x_a, bool), np.asarray(x_b, bool)
    b = int((~x_a & x_b).sum())          # А без нарушения, Б с нарушением
    c = int((x_a & ~x_b).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(min(1.0, 2 * binom.cdf(min(b, c), b + c, 0.5)))


def boot_ci(x, n_boot, seed, alpha=0.05):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def wil(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x != 0)]
    if len(x) < 5:
        return float("nan")
    return float(wilcoxon(x).pvalue)


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    s = f"{x:.{d}f}"
    return s.replace(".", ",")


def pct(k, n):
    return f"{k}/{n} ({fmt(100.0 * k / n, 1)} %)" if n else "–"


def qv(r, key, tag, name):
    return r[key]["q"][tag][name]


def choose_lam(rows, cfg):
    """Наибольшее λ_вр сетки, при котором нижние границы 95 % доверительных интервалов средних по исследованиям
    разностей Dice ЛЖ и среднего по классам Dice (А - Б, среднее по КД и КС) не ниже -δ; иначе наименьшее λ_вр."""
    tab = []
    best = None
    for lt in cfg["lam_grid"]:
        key = f"A{lt:g}"
        rr = [r for r in rows if key in r and "B" in r]
        if not rr:
            continue
        dd = [np.mean([qv(r, key, t, "dice_LV") - qv(r, "B", t, "dice_LV") for t in ("ED", "ES")]) for r in rr]
        dm = [np.mean([qv(r, key, t, "dice") - qv(r, "B", t, "dice") for t in ("ED", "ES")]) for r in rr]
        mu, lo, hi = boot_ci(dd, cfg["n_boot"], cfg["seed"])
        lo_m = boot_ci(dm, cfg["n_boot"], cfg["seed"])[1]
        viol_a = np.mean([measures(r, key, cfg)["any"] for r in rr])
        viol_b = np.mean([measures(r, "B", cfg)["any"] for r in rr])
        tab.append({"lam_t": lt, "n": len(rr), "dDice_LV": mu, "lo": lo, "hi": hi, "dDice_mean": float(np.mean(dm)),
                    "viol_A": float(viol_a), "viol_B": float(viol_b),
                    "chg": float(np.mean([r[key]["changed_vox_frac"] for r in rr])),
                    "forb_B": float(np.mean([measures(r, "B", cfg)["forb"] for r in rr])),
                    "forb_A": float(np.mean([measures(r, key, cfg)["forb"] for r in rr])),
                    "cc_B": float(np.mean([measures(r, "B", cfg)["topo_cc"] for r in rr])),
                    "cc_A": float(np.mean([measures(r, key, cfg)["topo_cc"] for r in rr])),
                    "spk_B": float(np.mean([measures(r, "B", cfg)["spike"] for r in rr])),
                    "spk_A": float(np.mean([measures(r, key, cfg)["spike"] for r in rr]))})
        tab[-1]["lo_mean"] = lo_m
        if math.isfinite(lo) and lo >= -cfg["delta"] and math.isfinite(lo_m) and lo_m >= -cfg["delta"]:
            best = lt
    if best is None:
        best = cfg["lam_grid"][0]
    return best, tab


# ------------------------------------------------------------------ сводка

def summary(cfg, info, lam_sel, lam_tab, groups):
    L = ["# og_exp12 – пространственно-временная модель (раздел 3.6), открытые данные ACDC, M&Ms-1", ""]
    L.append(f"Время: {time.strftime('%Y-%m-%d %H:%M')}. Варианты: Н – ансамбль сетей og_exp11 (argmax P̄, справочный); "
             "Б – пофазная гибридная модель (алгоритм 4.1 в каждой фазе, λ_вр = 0); А – пространственно-временная "
             "модель (3.5), блочный покоординатный спуск по фазам из решения Б.")
    L.append("")
    L.append("Параметры: θ_д источника из og_exp11 (S3) " + ", ".join(fmt(x, 4) for x in info["theta"]) +
             f"; граф фаз {'замкнутый' if cfg['closed'] else 'незамкнутый'}; σ_ф = {cfg['sigma_phi']}, "
             f"σ_I,вр = {cfg['sigma_I_t']}, σ_g,вр = {cfg['sigma_g_t']}, σ_P,вр = {cfg['sigma_P_t']}, μ_U = {cfg['mu_U']}; A^вр – Поттс; в варианте А топология масок фаз сохраняется (простая точка) – {cfg.get('topo_t')}, "
             f"A_ЛЖ,ПЖ = {cfg['a_forb_t']}; ψ = {cfg['psi']} (камеры, (3.17)), ψ_М = {cfg['psiM']} ((3.18)); "
             f"порог скачка кривой {cfg['spike']}; δ = {cfg['delta']}. Значения ψ, ψ_М, δ, σ – параметры эксперимента, "
             "не идентифицированные по эталону промежуточных фаз (его в открытых данных нет).")
    L.append("")
    if lam_tab:
        L += ["## Выбор λ_вр по калибровочной выборке ACDC", "",
              "| λ_вр | n | ΔDice ЛЖ (А − Б) [95 % ДИ] | ΔDice средн. | изменено вокселей, % | forb Б → А | topo_cc Б → А | spike Б → А |",
              "|---|---|---|---|---|---|---|---|"]
        for t in lam_tab:
            L.append(f"| {fmt(t['lam_t'], 2)} | {t['n']} | {fmt(t['dDice_LV'], 4)} [{fmt(t['lo'], 4)}; {fmt(t['hi'], 4)}] | "
                     f"{fmt(t['dDice_mean'], 4)} | {fmt(100 * t['chg'], 2)} | {fmt(t['forb_B'], 2)} → {fmt(t['forb_A'], 2)} | "
                     f"{fmt(t['cc_B'], 2)} → {fmt(t['cc_A'], 2)} | {fmt(t['spk_B'], 2)} → {fmt(t['spk_A'], 2)} |")
        L += ["", f"Выбрано λ_вр = {fmt(lam_sel, 2)} (наибольшее значение сетки, при котором нижние границы ДИ ΔDice ЛЖ и ΔDice среднего по классам ≥ −δ).", ""]
    key = f"A{lam_sel:g}"
    for gname, rows in groups:
        rows = [r for r in rows if r and "B" in r and key in r]
        if not rows:
            continue
        n = len(rows)
        L += [f"## {gname} (n = {n})", ""]
        Ss = [r["S"] for r in rows]
        agree = [r["ref_meta"].get("agree") for r in rows if "agree" in r["ref_meta"]]
        L.append(f"Число фаз S: медиана {int(np.median(Ss))}, от {min(Ss)} до {max(Ss)}. Эталонные фазы (кадры с разметкой) "
                 f"совпадают с указанными в описании набора: {sum(agree)}/{len(agree)}." if agree else
                 f"Число фаз S: медиана {int(np.median(Ss))}, от {min(Ss)} до {max(Ss)}.")
        L.append("")
        M = {v: [measures(r, v, cfg) for r in rows] for v in ("N", "B", key)}
        L += ["### Гипотеза 3.6.1: исследования с нарушением временных ограничений", "",
              "| Ограничение | Н | Б | А | b / c | p (Мак-Немар, А – Б) |", "|---|---|---|---|---|---|"]
        for nm, lab in (("topo_cc", "(3.15): число компонент"), ("topo_cav", "(3.15): число полостей"),
                        ("topo_tun", "(3.15): число туннелей"), ("topo", "(3.15) согласованность топологии, всего"), ("forb", "(3.16) пара ЛЖ – ПЖ на временных рёбрах"),
                        ("vol", f"(3.17) объём камер, ψ = {cfg['psi']}"), ("myo", f"(3.18) объём миокарда ЛЖ, ψ_М = {cfg['psiM']}"),
                        ("any", "любое из (3.15)–(3.18)"), ("any_nt", "любое из (3.15)–(3.18) без туннелей"), ("spike", f"скачок кривой «объём – время» > {cfg['spike']}")):
            xs = {v: [int(m[nm] > 0) for m in M[v]] for v in M}
            b, c, p = mcnemar(xs[key], xs["B"])
            L.append(f"| {lab} | {pct(sum(xs['N']), n)} | {pct(sum(xs['B']), n)} | {pct(sum(xs[key]), n)} | {b} / {c} | {fmt(p, 4)} |")
        L += ["", "b – исследований с нарушением только в Б, c – только в А.", "",
              "Чувствительность к допуску ψ (3.17), доля исследований с нарушением:", "",
              "| ψ | " + " | ".join(fmt(x, 2) for x in cfg["psi_grid"]) + " |", "|---|" + "---|" * len(cfg["psi_grid"])]
        for v, lab in (("B", "Б"), (key, "А")):
            L.append(f"| {lab} | " + " | ".join(fmt(np.mean([measures(r, v, cfg, psi=x)["vol"] > 0 for r in rows]), 3)
                                                for x in cfg["psi_grid"]) + " |")
        L += ["", "| ψ_М | " + " | ".join(fmt(x, 2) for x in cfg["psiM_grid"]) + " |", "|---|" + "---|" * len(cfg["psiM_grid"])]
        for v, lab in (("B", "Б"), (key, "А")):
            L.append(f"| {lab} | " + " | ".join(fmt(np.mean([measures(r, v, cfg, psiM=x)["myo"] > 0 for r in rows]), 3)
                                                for x in cfg["psiM_grid"]) + " |")
        L += ["", "Средние числа нарушений на исследование (рёбер графа фаз / вокселей / фаз), парный критерий Уилкоксона А – Б:", "",
              "| Мера | Н | Б | А | А < Б / А > Б | p |", "|---|---|---|---|---|---|"]
        for nm in ("topo_cc", "topo_cav", "topo_tun", "forb", "vol", "myo", "spike"):
            dd = np.array([ma[nm] - mb[nm] for ma, mb in zip(M[key], M["B"])], float)
            L.append(f"| {nm} | " + " | ".join(fmt(np.mean([m[nm] for m in M[v]]), 2) for v in ("N", "B", key)) +
                     f" | {int((dd < 0).sum())} / {int((dd > 0).sum())} | {fmt(wil(dd), 4)} |")
        L += ["", "### Гипотеза 3.6.2: точность в фазах КД и КС (эталонные фазы)", "",
              "| Показатель | Н | Б | А | А − Б [95 % ДИ] | p (Уилкоксон) |", "|---|---|---|---|---|---|"]
        for tag in ("ED", "ES"):
            for c in CLS:
                for mt, d in (("dice", 3), ("hd95", 1)):
                    nm = f"{mt}_{c}"
                    vals = {v: np.array([qv(r, v, tag, nm) for r in rows], float) for v in ("N", "B", key)}
                    diff = vals[key] - vals["B"]
                    mu, lo, hi = boot_ci(diff, cfg["n_boot"], cfg["seed"])
                    ms = lambda x: f"{fmt(np.nanmean(x), d)} ± {fmt(np.nanstd(x), d)}"
                    L.append(f"| {('КД' if tag == 'ED' else 'КС')}, {mt.upper()} {c} | {ms(vals['N'])} | {ms(vals['B'])} | "
                             f"{ms(vals[key])} | {fmt(mu, d + 1)} [{fmt(lo, d + 1)}; {fmt(hi, d + 1)}] | {fmt(wil(diff), 4)} |")
        dl = [np.mean([qv(r, key, t, "dice_LV") - qv(r, "B", t, "dice_LV") for t in ("ED", "ES")]) for r in rows]
        mu, lo, hi = boot_ci(dl, cfg["n_boot"], cfg["seed"])
        L += ["", f"Не хуже по Dice ЛЖ (среднее по КД и КС): А − Б = {fmt(mu, 4)} [{fmt(lo, 4)}; {fmt(hi, 4)}], "
              f"граница −δ = {fmt(-cfg['delta'], 3)}: {'выполнено' if lo >= -cfg['delta'] else 'не выполнено'}.", ""]
        L += ["### Фазы КД и КС по (3.23) и фракция выброса", "",
              "| Показатель | Н | Б | А |", "|---|---|---|---|"]
        for nm, lab in (("dED", "КД"), ("dES", "КС")):
            for thr, tl in ((0, "совпадает с эталонной"), (1, "отличие ≤ 1 фазы")):
                L.append(f"| {lab}: {tl} | " + " | ".join(pct(sum(m[nm] <= thr for m in M[v]), n) for v in ("N", "B", key)) + " |")
            L.append(f"| {lab}: среднее отличие, фаз | " + " | ".join(fmt(np.mean([m[nm] for m in M[v]]), 2) for v in ("N", "B", key)) + " |")
        for nm, lab in (("ef_err_ref", "|ΔФВ|, эталонные фазы"), ("ef_err_auto", "|ΔФВ|, фазы (3.23)")):
            L.append(f"| {lab} | " + " | ".join(fmt(np.nanmean([m[nm] for m in M[v]]), 3) for v in ("N", "B", key)) + " |")
        A = [r[key] for r in rows]
        L += ["", "### Метод (вариант А)", "",
              f"Проходов по фазам: среднее {fmt(np.mean([a['sweeps'] for a in A]), 2)}, наибольшее {max(a['sweeps'] for a in A)} "
              f"(предел {cfg['max_sweeps']}); монотонность E_пв нарушена в {sum(not a['monotone'] for a in A)} исследованиях; "
              f"запусков алгоритма 4.1 без стационарности {sum(a['nonstat'] for a in A)}; изменено вокселей относительно Б "
              f"{fmt(100 * np.mean([a['changed_vox_frac'] for a in A]), 2)} %; фаз со стартом из соседней фазы "
              f"{sum(r.get('init_from_neighbor', 0) for r in rows)}; E_пв(А)/E_пв(Б) "
              f"{fmt(np.mean([a['E_hist'][-1] / a['E_hist'][0] for a in A if a['E_hist'][0]]), 4)}. "
              f"Время на исследование: Б {fmt(np.mean([r['B']['time'] for r in rows]), 0)} с, "
              f"А {fmt(np.mean([a['time'] for a in A]), 0)} с.", ""]
    fails = [r["id"] for _, rows in groups for r in rows if r and "fail" in r]
    if fails:
        L += [f"Исследования без начального приближения: {', '.join(fails)}.", ""]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def write_csv(cfg, lam_sel, groups):
    key = f"A{lam_sel:g}"
    rows_out = []
    for gname, rows in groups:
        for r in rows:
            if not r or "B" not in r or key not in r:
                continue
            for v, lab in (("N", "N"), ("B", "B"), (key, "A")):
                m = measures(r, v, cfg)
                row = {"group": gname, "id": r["id"], "vendor": r["vendor"], "S": r["S"], "variant": lab}
                row.update({k: m[k] for k in m})
                for tag in ("ED", "ES"):
                    for c in CLS:
                        row[f"{tag}_dice_{c}"] = qv(r, v, tag, f"dice_{c}")
                        row[f"{tag}_hd95_{c}"] = qv(r, v, tag, f"hd95_{c}")
                row["vol_LV_ml"] = " ".join(f"{x * r['vox_ml']:.2f}" for x in r[v]["n"][0])
                row["vol_MYO_ml"] = " ".join(f"{x * r['vox_ml']:.2f}" for x in r[v]["n"][1])
                row["vol_RV_ml"] = " ".join(f"{x * r['vox_ml']:.2f}" for x in r[v]["n"][2])
                rows_out.append(row)
    if rows_out:
        with open(os.path.join(OUT, "st_studies.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)


# ------------------------------------------------------------------ главная

def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--acdc", default=DEF_ACDC)
    ap.add_argument("--mms", default=DEF_MMS)
    ap.add_argument("--res11", default=DEF_RES11, help="папка results11 (сети models/, setup.json, s3_source.json)")
    ap.add_argument("--out", default=os.path.join(HERE, "results12c"))
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--lam", type=float, default=None, help="задать λ_вр без выбора по калибровочной выборке")
    ap.add_argument("--mms-per-vendor", type=int, default=None, help="предел числа пациентов M&Ms на производителя (0 - все)")
    ap.add_argument("--no-mms", action="store_true")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    cfg = dict(QUICK if a.quick else ST)
    if a.mms_per_vendor is not None:
        cfg["mms_per_vendor"] = a.mms_per_vendor
    acdc = list_acdc4d(a.acdc) if os.path.isdir(a.acdc) else []
    mms = [c for c in (list_mms4d(a.mms) if os.path.isdir(a.mms) else []) if not c["vendor"].endswith("unknown")]
    setup = jload(os.path.join(a.res11, "setup.json"))
    src = jload(os.path.join(a.res11, "s3_source.json"))
    mdir = os.path.join(a.res11, "models")
    models_ok = all(os.path.exists(os.path.join(mdir, f"member{s}.pt")) for s in range(1, NET["n_mc"] + 1))
    if a.describe:
        vs = {}
        for c in mms:
            vs[c["vendor"]] = vs.get(c["vendor"], 0) + 1
        print(f"ACDC: 4D-серий с двумя размеченными кадрами {len(acdc)} "
              f"(из них пациентов 101-150: {sum(Dd_num(c['patient']) > 100 for c in acdc)})")
        print(f"M&Ms-1: 4D-серий {len(mms)}; по производителям {vs}")
        print(f"results11: сети {'найдены' if models_ok else 'НЕ НАЙДЕНЫ'} ({mdir}); setup.json "
              f"{'есть' if setup else 'НЕТ'}; s3_source.json {'есть' if src else 'НЕТ'}")
        if acdc:
            V = load4d(acdc[0])
            print(f"Проверка чтения {acdc[0]['id']}: {'ok, ' + str(V['I'].shape) if V else 'не прочитано'}")
        return
    if not models_ok or not src:
        sys.exit(f"Нет сетей или s3_source.json в {a.res11}: укажите --res11 <папка results11 og_exp11>")
    t0 = time.time()
    theta = src["theta_src"]
    info = {"theta": theta}
    log(f"og_exp12: {'пробный' if a.quick else 'полный'} расчёт; рабочих процессов {a.workers}")
    # выборки: те же разбиения, что в og_exp11
    by = {c["patient"]: c for c in acdc}
    if setup:
        cal = [by[p] for p in setup["acdc_calib"] if p in by]
        ctl = [by[p] for p in setup["acdc_control"] if p in by]
        msplit = setup.get("mms_split", {})
    else:
        rest = [c for c in acdc if Dd_num(c["patient"]) > 100]
        cal, ctl, msplit = rest[:20], rest[20:], {}
    cal = cal[:cfg["n_calib"]]
    if a.quick:
        ctl = ctl[:cfg["n_ctl_acdc"]]
    mgroups = []
    if not a.no_mms:
        vendors = sorted({c["vendor"] for c in mms})
        for v in vendors:
            cs = [c for c in mms if c["vendor"] == v]
            if v in msplit:
                ctl_ids = set(msplit[v][1])
                cs = [c for c in cs if c["patient"] in ctl_ids]
            if cfg["mms_per_vendor"]:
                cs = cs[:cfg["mms_per_vendor"]]
            if cs:
                mgroups.append((v, cs))
    jdump({"cfg": {k: (str(x) if isinstance(x, float) and math.isinf(x) else x) for k, x in cfg.items()},
           "acdc_calib": [c["id"] for c in cal], "acdc_control": [c["id"] for c in ctl],
           "mms": {v: [c["id"] for c in cs] for v, cs in mgroups}, "theta": theta}, os.path.join(OUT, "setup12.json"))
    fields = Fields(mdir, a.device)
    log(f"Устройство {fields.dev}")
    import stcore12
    stcore12.warmup()
    ctx = mp.get_context("spawn")
    groups = []
    with ctx.Pool(a.workers) as pool:
        if a.lam is None:
            rows = process(pool, a.workers, cal, "acdc_calib", fields, theta, cfg, cfg["lam_grid"], "Калибровка ACDC")
            lam_sel, lam_tab = choose_lam(rows, cfg)
        else:
            lam_sel, lam_tab = a.lam, []
        jdump({"lam_t": lam_sel, "table": lam_tab}, os.path.join(OUT, "lam_select.json"))
        log(f"λ_вр = {lam_sel}")
        rows = process(pool, a.workers, ctl, "acdc_control", fields, theta, cfg, [lam_sel], "Контроль ACDC")
        groups.append(("ACDC, контрольная выборка", rows))
        summary(cfg, info, lam_sel, lam_tab, groups); write_csv(cfg, lam_sel, groups)
        allm = []
        for v, cs in mgroups:
            rows = process(pool, a.workers, cs, "mms_" + v.split()[-1], fields, theta, cfg, [lam_sel], v)
            groups.append((v, rows)); allm += rows
            summary(cfg, info, lam_sel, lam_tab, groups + ([("M&Ms-1, все производители", allm)] if len(mgroups) > 1 else []))
            write_csv(cfg, lam_sel, groups)
        if len(mgroups) > 1:
            groups.append(("M&Ms-1, все производители", allm))
    summary(cfg, info, lam_sel, lam_tab, groups)
    write_csv(cfg, lam_sel, [g for g in groups if not g[0].endswith("все производители")])
    jdump({"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "workers": a.workers,
           "time_total_s": time.time() - t0}, os.path.join(OUT, "environment.json"))
    log(f"Готово за {(time.time() - t0) / 3600:.2f} ч; результаты - {OUT}")


def Dd_num(p):
    s = "".join(ch for ch in p if ch.isdigit())
    return int(s) if s else 0


if __name__ == "__main__":
    main()
