"""Критерии внутренней согласованности (раздел 5.1) и метод самокалибровки (раздел 5.2, алгоритм 5.1).

Критерии (определение 5.2), значения в [0, 1]:
  J_мяг (5.3)   - мягкая связность: доля классов ЛЖ, миокард ЛЖ, ПЖ с N_cc > 1 (мягких отношений в графе нет);
  J_восст (5.4) - доля вокселей, меняемых восстановлением допустимости;
  J_уст (5.5)   - min{1, |E_out(I^(n)) - E_out(I)| / Δ_апр(I, I^(n))}, тёплый старт от u_out(I) (подраздел 5.2.3);
  J_зап (5.6)   - доля вокселей множества 𝒱 теоремы 4.4 в области уточнения.
J_уст^Dice - дополнительный показатель. Общие случайные числа: генератор default_rng([seed, номер объёма, n]).
"""
import math

import numpy as np

import data8 as d8
import exp8 as X8
import model10 as M
import ogr10 as O

CRIT = ["J_soft", "J_rest", "J_stab", "J_marg"]


# ------------------------------------------------------------------ оценка уровня шума (5.10)

def noise_mad(I):
    L = -6.0 * I[1:-1, 1:-1, 1:-1]
    for ax in range(3):
        sl_p = [slice(1, -1)] * 3; sl_m = [slice(1, -1)] * 3
        sl_p[ax] = slice(2, None); sl_m[ax] = slice(0, -2)
        L = L + I[tuple(sl_p)] + I[tuple(sl_m)]
    if L.size == 0:
        return 0.0
    med = np.median(L)
    return float(np.median(np.abs(L - med)) * 1.482602218505602 / math.sqrt(42.0))


# ------------------------------------------------------------------ метрики качества

def dice_cls(u, gt, k):
    a, b = u == k, gt == k
    s = a.sum() + b.sum()
    return 2.0 * (a & b).sum() / s if s else float("nan")


def dice_mean(u, gt):
    return float(np.nanmean([dice_cls(u, gt, k) for k in (1, 2, 3)]))


def hd95(u, gt, k, spacing):
    from scipy import ndimage as ndi
    a, b = u == k, gt == k
    if not a.any() or not b.any():
        return float("nan")
    sa = a & ~ndi.binary_erosion(a); sb = b & ~ndi.binary_erosion(b)
    da = ndi.distance_transform_edt(~sb, sampling=spacing)[sa]
    db = ndi.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))


def quality(u, V):
    gt, sp = V["gt"], V["spacing"]
    r = {"dice": dice_mean(u, gt)}
    for k, nm in ((1, "LV"), (2, "MYO"), (3, "RV")):
        r[f"dice_{nm}"] = dice_cls(u, gt, k)
        r[f"hd95_{nm}"] = hd95(u, gt, k, sp)
        vr = float((gt == k).sum())
        r[f"vol_err_{nm}"] = abs(float((u == k).sum()) - vr) / vr if vr else float("nan")
    return r


# ------------------------------------------------------------------ критерии на одном объёме

def criteria(V, theta, prior, seed, vidx, n_noise=2, c_noise=0.5, want_quality=False):
    In, sp = V["In"], V["spacing"]
    g = O.graph(sp)
    lam = theta[8]
    P, D, W = M.representation(In, sp, theta, prior)
    uhat, ut, ok = O.init(D, W, g, lam)
    out = {"init_ok": bool(ok)}
    if not ok:
        out.update({c: 1.0 for c in CRIT}); out["J_stab_dice"] = 1.0
        if want_quality:
            out.update(quality(uhat * 0, V))
        return out
    out["J_rest"] = float((ut != uhat).mean())
    u, E, stat, fixed = O.solve(D, W, P, g, lam, u0=ut)
    ncc = X8.ncc_all(u, 4)
    out["J_soft"] = float(np.mean([ncc[k] > 1 for k in (1, 2, 3)]))
    th1 = O.theta_field(P)
    rel = ~fixed
    m = O.margins(u, D, W, th1, g, lam, rel)
    s_noise = noise_mad(In)
    rs, rd, rm = [], [], []
    for n in range(1, n_noise + 1):
        rng = np.random.default_rng([seed, vidx, n])
        In2 = In + c_noise * s_noise * rng.standard_normal(In.shape)
        P2, D2, W2 = M.representation(In2, sp, theta, prior)
        u2, E2, _, _ = O.solve(D2, W2, P2, g, lam, u0=u, fixed=fixed)
        dap = O.delta_apr(D, W, D2, W2, lam, float(g.A.max()))
        dE = abs(E2 - E)
        rs.append(0.0 if dap == 0 and dE == 0 else min(1.0, dE / dap if dap > 0 else 1.0))
        rd.append(1.0 - dice_mean(u2, u))
        beta = O.beta_field(D, W, D2, W2, lam, float(g.A.max()))
        th2 = O.theta_field(P2)
        Vset = rel & (m <= beta + np.abs(th1 - th2))
        rm.append(float(Vset.sum()) / max(int(rel.sum()), 1))
    out["J_stab"] = float(np.mean(rs))
    out["J_stab_dice"] = float(np.mean(rd))
    out["J_marg"] = float(np.mean(rm))
    out["E_out"] = float(E)
    if want_quality:
        out.update(quality(u, V))
    return out


def segment(V, theta, prior):
    """Результат модели (алгоритм 4.1) и качество по эталону."""
    In, sp = V["In"], V["spacing"]
    g = O.graph(sp)
    lam = theta[8]
    P, D, W = M.representation(In, sp, theta, prior)
    u, E, stat, fixed = O.solve(D, W, P, g, lam)
    if u is None:
        u = np.zeros(In.shape, np.int64)
    return u


def composite(rows, w):
    Jm = np.array([[r[c] for c in CRIT] for r in rows]).mean(0)
    return float(np.dot(w, Jm)), Jm


# ------------------------------------------------------------------ Кендалл (5.9) и выбор весов

def kendall(score, target):
    """τ_К по (5.9): пары с совпадением дают нулевой вклад."""
    s = np.asarray(score); t = np.asarray(target); n = s.size
    acc = 0.0
    for p in range(n):
        acc += float(np.sum(np.sign(s[p + 1:] - s[p]) * np.sign(t[p + 1:] - t[p])))
    return 2.0 * acc / (n * (n - 1)) if n > 1 else float("nan")


def simplex_grid(m, steps):
    out = []
    def rec(prefix, left, k):
        if k == m - 1:
            out.append(prefix + [left]); return
        for i in range(left + 1):
            rec(prefix + [i], left - i, k + 1)
    rec([], steps, 0)
    return [np.array(v, float) / steps for v in out]


def choose_weights(Jmat, dice, steps=4):
    """ω̂ (5.9): наибольший τ_К между -J и средним Dice; при равенстве - первая точка сетки."""
    best, bw, taus = -np.inf, None, []
    for w in simplex_grid(len(CRIT), steps):
        J = Jmat @ w
        t = kendall(-J, dice)
        taus.append((w, t))
        if t > best + 1e-12:
            best, bw = t, w
    return bw, best, taus


def lhs(n, d, rng):
    X = np.empty((n, d))
    for j in range(d):
        X[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return X


# ------------------------------------------------------------------ алгоритм 5.1

class Budget(Exception):
    pass


def nelder_mead(f, x0, h, budget, dx, dJ, log):
    """Метод Нелдера - Мида в нормированных координатах: начальный симплекс x0 ± h e_l
    (знак «+» при x0_l <= 1/2), отсечение на [0, 1], остановка (5.16) или по бюджету."""
    n = x0.size
    S = [x0.copy()]
    for l in range(n):
        e = np.zeros(n); e[l] = h if x0[l] <= 0.5 else -h
        S.append(np.clip(x0 + e, 0.0, 1.0))
    fv = []
    try:
        for x in S:
            fv.append(f(x))
        while True:
            idx = sorted(range(n + 1), key=lambda i: (fv[i], i))
            S = [S[i] for i in idx]; fv = [fv[i] for i in idx]
            if max(np.max(np.abs(S[k] - S[0])) for k in range(1, n + 1)) <= dx and fv[-1] - fv[0] <= dJ:
                log["stop"] = "допуски (5.16)"; break
            c = np.mean(S[:-1], axis=0)
            xr = np.clip(c + (c - S[-1]), 0, 1); fr = f(xr)
            if fv[0] <= fr < fv[-2]:
                S[-1], fv[-1] = xr, fr; continue
            if fr < fv[0]:
                xe = np.clip(c + 2.0 * (c - S[-1]), 0, 1); fe = f(xe)
                if fe < fr:
                    S[-1], fv[-1] = xe, fe
                else:
                    S[-1], fv[-1] = xr, fr
                continue
            if fr < fv[-1]:
                xc = np.clip(c + 0.5 * (xr - c), 0, 1); fc = f(xc)
                if fc <= fr:
                    S[-1], fv[-1] = xc, fc; continue
            else:
                xc = np.clip(c + 0.5 * (S[-1] - c), 0, 1); fc = f(xc)
                if fc < fv[-1]:
                    S[-1], fv[-1] = xc, fc; continue
            for k in range(1, n + 1):
                S[k] = S[0] + 0.5 * (S[k] - S[0]); fv[k] = f(S[k])
    except Budget:
        log["stop"] = "бюджет"


def algorithm51(f_fine, f_coarse, x0, seed, cfg, log):
    """Алгоритм 5.1 в нормированных координатах. f_* - отображения x -> значение критерия.
    Возвращает лучшую вычисленную на исходном уровне точку и протокол."""
    n = x0.size
    hist = []                 # все вычисления на исходном уровне: (x, J)
    cache = {}

    def ff(x):
        key = x.tobytes()
        if key in cache:
            return cache[key]
        if len(hist) >= cfg["n_eval"]:
            raise Budget()
        v = float(f_fine(x)); cache[key] = v; hist.append((x.copy(), v))
        return v

    ff(x0)                                                                   # шаг 1
    rng = np.random.default_rng([seed, 51])
    pop = np.vstack([x0[None], lhs(cfg["n_pop"] - 1, n, rng)])             # шаг 2
    Jc = np.array([f_coarse(x) for x in pop])
    log["n_coarse"] = len(pop)
    for gen in range(cfg["n_gen"]):
        for j in range(cfg["n_pop"]):
            others = [i for i in range(cfg["n_pop"]) if i != j]
            j1, j2, j3 = rng.choice(others, 3, replace=False)
            mask = rng.random(n) < cfg["p_cross"]
            mask[rng.integers(n)] = True
            v = np.where(mask, pop[j1] + cfg["c_mut"] * (pop[j2] - pop[j3]), pop[j])
            v = np.clip(v, 0.0, 1.0)
            Jv = float(f_coarse(v)); log["n_coarse"] += 1
            if Jv <= Jc[j]:
                pop[j], Jc[j] = v, Jv
    jb = int(np.argmin(Jc))                                                  # первая наименьшая
    nm_log = {}
    nelder_mead(ff, pop[jb].copy(), cfg["h_nm"], cfg["n_eval"], cfg["dx"], cfg["dJ"], nm_log)   # шаг 3
    log["nm_stop"] = nm_log.get("stop", "")
    k = min(range(len(hist)), key=lambda i: (hist[i][1], i))                # шаг 4
    log["n_fine"] = len(hist)
    log["trace"] = [(h[0].tolist(), h[1]) for h in hist]
    return hist[k][0], hist[k][1]


def nm_prog9(f_theta, theta0, budget, log):
    """Вариант текущей программы 9 (для проверки необходимости Д9.9): метод Нелдера - Мида в координатах
    y = (θ для a_k, c_k; ln θ для остальных), начальный симплекс - смещение на 5 % значения координаты
    (0,00025 для нулевой), абсолютные допуски xatol = 1e-2, fatol = 1e-3 (как в scipy)."""
    lin = np.array(M.LIN)
    y0 = np.where(lin, theta0, np.log(theta0))
    n = y0.size
    S = [y0.copy()]
    for l in range(n):
        y = y0.copy(); y[l] = y[l] * 1.05 if y[l] != 0 else 0.00025
        S.append(y)
    cnt = [0]

    def f(y):
        if cnt[0] >= budget:
            raise Budget()
        cnt[0] += 1
        return float(f_theta(np.where(lin, y, np.exp(y))))
    fv = []
    try:
        for y in S:
            fv.append(f(y))
        while True:
            idx = sorted(range(n + 1), key=lambda i: (fv[i], i))
            S = [S[i] for i in idx]; fv = [fv[i] for i in idx]
            if max(np.max(np.abs(S[k] - S[0])) for k in range(1, n + 1)) <= 1e-2 and fv[-1] - fv[0] <= 1e-3:
                break
            c = np.mean(S[:-1], axis=0)
            yr = c + (c - S[-1]); fr = f(yr)
            if fv[0] <= fr < fv[-2]:
                S[-1], fv[-1] = yr, fr; continue
            if fr < fv[0]:
                ye = c + 2.0 * (c - S[-1]); fe = f(ye)
                S[-1], fv[-1] = (ye, fe) if fe < fr else (yr, fr); continue
            if fr < fv[-1]:
                yc = c + 0.5 * (yr - c); fc = f(yc)
                if fc <= fr:
                    S[-1], fv[-1] = yc, fc; continue
            else:
                yc = c + 0.5 * (S[-1] - c); fc = f(yc)
                if fc < fv[-1]:
                    S[-1], fv[-1] = yc, fc; continue
            for k in range(1, n + 1):
                S[k] = S[0] + 0.5 * (S[k] - S[0]); fv[k] = f(S[k])
    except Budget:
        pass
    k = int(np.argmin(fv))
    log["n_eval"] = cnt[0]
    return np.where(lin, S[k], np.exp(S[k])), fv[k]
