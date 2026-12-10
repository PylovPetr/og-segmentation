"""Алгоритмы 4.1, 4.3, 4.4 на уровнях разрешения; проверки класса L_A и функционала (2.42)."""
import math
import time

import numpy as np
from scipy import ndimage as ndi

import og9_core as C

ST26 = np.ones((3, 3, 3), bool)

CFG = {
    "eps": 1e-3, "lam_gr": 0.5, "lam_con": 1.0, "sigma_P": 0.3, "mu_U": 1.0,
    "theta0": 0.025, "thetaU": 0.075, "thetaq": 0.05, "tauP": 0.9, "tauU": 0.1, "tauR": 0.1,
    "Nmax": 100, "deltaE": 1e-5, "deltaL": 5e-4,
    "levels": 3, "r_band_factor": 1.0, "n_expand": 2,
}


class Level:
    """Уровень разрешения: стоимости D, поле P (для порогов, приоритетов, опорных множеств), веса рёбер
    (уровень 0 - вычисляются при обращении по I, P, U; уровни n >= 1 - хранятся, (4.41))."""

    def __init__(self, n, D, P, spacing, g, cfg, I=None, sigma_I=None, Wst=None, io=None, parent_shape=None):
        self.n = n
        self.D = np.ascontiguousarray(D)
        self.P = np.ascontiguousarray(P)
        self.shape = D.shape[1:]
        self.spacing = tuple(spacing)
        self.g = g
        self.io = io                      # коэффициенты огрубления, по которым уровень получен из n - 1
        self.parent_shape = parent_shape
        self.U = (1.0 - self.P.max(0)).astype(np.float32)
        sp = np.sort(self.P, 0)
        self.q = (sp[-1] - sp[-2]).astype(np.float64)
        self.theta = cfg["theta0"] + cfg["thetaU"] * (1.0 - self.U) + cfg["thetaq"] * self.q   # (4.9)
        if Wst is None:
            self.stored = False
            self.Wst = np.zeros((13, 1, 1, 1, 1), np.float32)
            self.I = np.ascontiguousarray(I.astype(np.float32))
            self.isI = 1.0 / (2.0 * sigma_I ** 2)
        else:
            self.stored = True
            self.Wst = Wst
            self.I = np.zeros((1, 1, 1), np.float32)
            self.isI = 0.0
        self.isP = 1.0 / (2.0 * cfg["sigma_P"] ** 2)
        self.cU = 0.5 * cfg["mu_U"]
        self.nrm = 1.0 / (1.0 + cfg["mu_U"])
        self.Pw = self.P if not self.stored else np.zeros((g.K, 1, 1, 1), np.float32)
        self.Uw = self.U if not self.stored else np.zeros((1, 1, 1), np.float32)

    def wargs(self):
        return (self.stored, self.Wst, C.OPOS, C.OPP, self.I, self.Pw, self.Uw, self.isI, self.isP, self.cU, self.nrm)

    @property
    def N(self):
        return int(np.prod(self.shape))


def make_level0(I, P, spacing, g, cfg, sigma_I):
    D = (-np.log(P + cfg["eps"])).astype(np.float32)
    return Level(0, D, P.astype(np.float32), spacing, g, cfg, I=I, sigma_I=sigma_I)


def coarsen_factors(lv, g):
    """Полуогрубление (4.38); ось A-скана (0) не огрубляется при ограничениях слоёв."""
    d = np.array(lv.spacing, float) * 1.0
    n = np.array(lv.shape)
    dmax = d.max()
    Q = [m for m in range(3) if 2.0 * d[m] <= math.sqrt(2.0) * dmax + 1e-12 and n[m] >= 2]
    if not Q:
        Q = [m for m in range(3) if n[m] >= 2]
    if g.presence or g.ordflag:
        Q = [m for m in Q if m != 0]
    io = np.ones(3, np.int64)
    for m in Q:
        io[m] = 2
    return io


def coarsen(lv, cfg, wdtype=np.float64):
    """Уровень n + 1 по (4.37), (4.40), (4.41)."""
    g = lv.g
    io = coarsen_factors(lv, g)
    cshape = tuple(int(math.ceil(lv.shape[m] / io[m])) for m in range(3))
    Dc, Pc, _ = C.aggregate_unary(lv.D, lv.P, io, np.array(cshape, np.int64))
    Wc = np.zeros((13, g.K) + cshape, np.float64)
    C.aggregate_weights(np.array(lv.shape, np.int64), g.K, io, np.array(cshape, np.int64), C.OFFS,
                        C.CODE2OFF, *lv.wargs(), Wc)
    sp = tuple(lv.spacing[m] * io[m] for m in range(3))
    return Level(lv.n + 1, Dc, Pc, sp, g, cfg, Wst=Wc.astype(wdtype), io=io, parent_shape=lv.shape)


def prolong(u, lv_fine_shape, io):
    v = u
    for m in range(3):
        v = np.repeat(v, io[m], axis=m)
    return np.ascontiguousarray(v[:lv_fine_shape[0], :lv_fine_shape[1], :lv_fine_shape[2]]).astype(np.int64)


# ------------------------------------------------------------------ функционал и класс L_A

def ncc_all(u, K):
    return np.array([ndi.label(u == k, ST26)[1] for k in range(K)], dtype=np.int64)


def energy(u, lv, cfg):
    g = lv.g
    ep, ok = C.pair_energy(u, lv.D, C.OFFS, cfg["lam_gr"], g.A, g.F, g.rel, g.ordflag, *lv.wargs())
    ec = 0.0
    if g.lam_con > 0:
        n = ncc_all(u, g.K)
        ec = float(g.lam_con * sum(g.wcon[k] * max(0, n[k] - 1) for k in range(g.K)))
    return ep + ec, ok


def _ncav(X):
    lab, nb = ndi.label(np.pad(~X, 1, constant_values=True))
    return nb - 1


def in_LA(u, lv, cfg):
    g = lv.g
    _, ok = energy(u, lv, cfg)
    if not ok:
        return False, "пары"
    if g.adj_pairs.size:
        gam = C.adj_counts(u, C.OFFS, g.adjoff, g.K)
        for a, b in g.adj_pairs:
            if gam[a, b] < 1:
                return False, "смежность"
    for m in g.topo:
        X = m[u]
        if ndi.label(X, ST26)[1] != 1 or _ncav(X) != 0:
            return False, "топология"
    if g.presence:
        for k in range(g.K):
            if not (u == k).any(axis=0).all():
                return False, "наличие слоёв"
    return True, ""


# ------------------------------------------------------------------ порядки обхода

def lexkey(shape):
    """Ключ лексикографического порядка определения 2.11 (по nu_3, затем nu_2, затем nu_1) для линейных индексов."""
    nx, ny, nz = shape
    x, y, z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    return ((z * ny + y) * nx + x).ravel()


def colors(shape):
    nx, ny, nz = shape
    x, y, z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    return ((x % 2) + 2 * (y % 2) + 4 * (z % 2)).ravel()                      # (4.44)


def neighbor_diff(u):
    """Доля 26-соседей с другой меткой (множитель (4.5)) и признак границы разметки (соседи вне области не учитываются)."""
    n = u.shape
    diff = np.zeros(n, np.float32); cnt = np.zeros(n, np.float32)
    for s in C.OFFS:
        si, sj = _pair_slices(n, s)
        diff[si] += (u[si] != u[sj]); cnt[si] += 1
    return diff / np.maximum(cnt, 1), diff > 0


def _pair_slices(n, s):
    si, sj = [], []
    for c, m in zip(s, n):
        if c == 1:
            si.append(slice(0, m - 1)); sj.append(slice(1, m))
        elif c == -1:
            si.append(slice(1, m)); sj.append(slice(0, m - 1))
        else:
            si.append(slice(0, m)); sj.append(slice(0, m))
    return tuple(si), tuple(sj)


def boundary_mask(u):
    """∂u: воксели, у которых среди 26-соседей есть воксель с другой меткой (вне области - метка 0)."""
    up = np.pad(u, 1, constant_values=0)
    n = u.shape
    bd = np.zeros(n, bool)
    for s in C.OFFS:
        bd |= up[1 + s[0]:1 + s[0] + n[0], 1 + s[1]:1 + s[1] + n[1], 1 + s[2]:1 + s[2] + n[2]] != u
    return bd


def band(u, spacing, r):
    """Полоса (4.42)."""
    bd = boundary_mask(u)
    if not bd.any():
        return np.zeros(u.shape, bool)
    dist = ndi.distance_transform_edt(~bd, sampling=spacing)
    return dist <= r


def fixed_mask(u0, lv, cfg):
    """Опорные множества (4.2); Ω_rel - дополнение."""
    fixed = np.zeros(lv.shape, bool)
    for k in range(lv.g.K):
        fixed |= (u0 == k) & (lv.P[k] >= cfg["tauP"]) & (lv.U <= cfg["tauU"])
    return fixed


# ------------------------------------------------------------------ алгоритм 4.1 / 4.4

def run_ogr(u0, lv, cfg, rel_mask, mode="priority", threads=None, verify=True):
    """Алгоритм 4.1 из u0 ∈ L_A с областью уточнения rel_mask.
    mode: "priority" - обход по убыванию (4.5) (алгоритм 4.1); "color" - алгоритм 4.1 с порядком теоремы 4.9, а)
    (по цветам (4.44), внутри цвета - лексикографически); "parallel" - алгоритм 4.4.
    Значение E_OG отслеживается по принятым приращениям; при verify - пересчитывается после прохода."""
    import numba
    if threads is not None:
        numba.set_num_threads(int(threads))
    t0 = time.time()
    g = lv.g
    K = g.K
    n = lv.shape
    N = lv.N
    u = np.ascontiguousarray(u0.astype(np.int64).copy())
    ncc = ncc_all(u, K)
    gam = C.adj_counts(u, C.OFFS, g.adjoff, K)
    stamp = np.zeros(1, np.int64); mark = np.zeros(N, np.int64)
    owner = np.zeros(N, np.int64); queue = np.zeros(N, np.int64)
    E, _ = energy(u, lv, cfg)
    E0 = E
    info = {"passes": 0, "changes": 0, "bfs": 0, "stop": "", "dE_err": 0.0, "monotone": True,
            "ncc_mismatch": 0, "active": 0, "listed": 0, "t_a": 0.0, "t_b": 0.0, "t_prep": 0.0}
    lin = np.arange(N)
    key = lexkey(n)
    col = colors(n) if mode != "priority" else None
    lamnl = g.lam_nl()
    rel_flat = rel_mask.ravel()
    control = False
    wa = lv.wargs()
    for t in range(cfg["Nmax"]):
        tp = time.time()
        fr, bnd = neighbor_diff(u)
        pi = (lv.U * (1.0 - lv.q) * (1.0 + fr)).ravel()                                     # (4.5)
        act = rel_flat if control else (rel_flat & ((pi >= cfg["tauR"]) | bnd.ravel()))      # (4.6)
        idx = lin[act]
        info["active"] += int(idx.size)
        stats = np.zeros(4)
        if mode == "priority":
            order = idx[np.lexsort((key[act], -pi[act]))].astype(np.int64)
            info["t_prep"] += time.time() - tp
            ta = time.time()
            C.seq_pass(u, order, lv.D, lv.theta, C.OFFS, C.POS, cfg["lam_gr"], g.A, g.F, g.rel, g.ordflag,
                       g.presence, g.topo, *wa, g.adjoff, g.adjreq, g.wcon, g.lam_con, ncc, gam,
                       C.ADJ26, C.ADJ6, C.IN18, C.FACE, stamp, mark, owner, queue, stats)
            info["t_b"] += time.time() - ta
        else:
            order = idx[np.lexsort((key[act], col[act]))].astype(np.int64)
            cs = col[order]
            bounds = np.searchsorted(cs, np.arange(9))
            info["t_prep"] += time.time() - tp
            for c in range(8):
                vox = order[bounds[c]:bounds[c + 1]]
                if vox.size == 0:
                    continue
                if mode == "color":
                    ta = time.time()
                    C.seq_pass(u, vox, lv.D, lv.theta, C.OFFS, C.POS, cfg["lam_gr"], g.A, g.F, g.rel, g.ordflag,
                               g.presence, g.topo, *wa, g.adjoff, g.adjreq, g.wcon, g.lam_con, ncc, gam,
                               C.ADJ26, C.ADJ6, C.IN18, C.FACE, stamp, mark, owner, queue, stats)
                    info["t_b"] += time.time() - ta
                else:
                    ta = time.time()
                    dEl = np.empty((vox.size, K)); fe = np.zeros((vox.size, K), np.bool_)
                    flag = np.zeros(vox.size, np.bool_)
                    C.phase_a(u, vox, lv.D, lv.theta, lamnl, C.OFFS, C.POS, cfg["lam_gr"], g.A, g.F, g.rel,
                              g.ordflag, g.presence, g.topo, *wa, C.ADJ26, C.ADJ6, C.IN18, C.FACE, dEl, fe, flag)
                    tb = time.time()
                    C.phase_b(u, vox, flag, dEl, fe, lv.theta, g.adjoff, g.adjreq, g.wcon, g.lam_con, ncc, gam,
                              C.OFFS, C.POS, C.ADJ26, stamp, mark, owner, queue, stats)
                    info["t_a"] += tb - ta
                    info["t_b"] += time.time() - tb
        nch = int(stats[0])
        info["passes"] = t + 1
        info["changes"] += nch
        info["bfs"] += int(stats[1])
        info["listed"] += int(stats[3])
        Enew = E + stats[2]
        if verify:
            Ever, _ = energy(u, lv, cfg)
            info["dE_err"] = max(info["dE_err"], abs(Enew - Ever) / max(1.0, abs(Ever)))
            if Ever > E + 1e-9 * max(1.0, abs(E)):
                info["monotone"] = False
            nre = ncc_all(u, K)
            tracked = g.wcon > 0
            if not np.array_equal(ncc[tracked], nre[tracked]):
                info["ncc_mismatch"] += 1
            Enew = Ever
            ncc = nre
        dEt = (E - Enew) / (abs(E) + cfg["eps"])                                               # (4.11)
        dLt = nch / N
        E = Enew
        if control and nch == 0:
            info["stop"] = "стационарность"
            break
        control = (not control) and (nch == 0 or (dEt <= cfg["deltaE"] and dLt <= cfg["deltaL"]))
        if t + 1 == cfg["Nmax"]:
            info["stop"] = "предел проходов"
    info["time"] = time.time() - t0
    info["E0"] = E0
    if not verify:
        Ever, _ = energy(u, lv, cfg)
        info["dE_err"] = abs(E - Ever) / max(1.0, abs(Ever))
        nre = ncc_all(u, K)
        tracked = g.wcon > 0
        info["ncc_mismatch"] = int(not np.array_equal(ncc[tracked], nre[tracked]))
        E = Ever
    info["E"] = E
    return u, info


# ------------------------------------------------------------------ алгоритм 4.3

def build_levels(lv0, cfg, L):
    """Шаг 1 алгоритма 4.3: не более L уровней; прекращение при малых размерах (условия теоремы 2.4,
    упрощённо: не менее 8 вокселей вдоль каждой оси)."""
    levels = [lv0]
    t0 = time.time()
    while len(levels) < L:
        cur = levels[-1]
        io = coarsen_factors(cur, cur.g)
        cs = [int(math.ceil(cur.shape[m] / io[m])) for m in range(3)]
        if min(cs) < 8 or io.max() == 1:
            break
        levels.append(coarsen(cur, cfg))
    return levels, time.time() - t0


def multilevel(levels, cfg, restore_fn, mode="priority", threads=None, verify=True):
    """Алгоритм 4.3 на построенных уровнях. Возвращает результат и сведения по уровням."""
    t0 = time.time()
    L = len(levels)
    top = levels[-1]
    rec = {"levels": L, "per_level": [], "chain_ok": True, "chain_err": 0.0, "expand": 0}
    u0 = restore_fn(top.D, top.g)
    ok, why = in_LA(u0, top, cfg)
    rec["init_ok"] = bool(ok); rec["init_reason"] = why
    if not ok:
        rec["time"] = time.time() - t0
        return None, rec
    rel = ~fixed_mask(u0, top, cfg)
    u, inf = run_ogr(u0, top, cfg, rel, mode, threads, verify)
    rec["per_level"].append({"n": L - 1, "N": top.N, "band": top.N, "passes": inf["passes"],
                             "changes": inf["changes"], "time": inf["time"], "E": inf["E"], "stop": inf["stop"]})
    Eprev = inf["E"]
    rel0 = None
    for n in range(L - 2, -1, -1):
        lv = levels[n]
        io = levels[n + 1].io
        uin = prolong(u, lv.shape, io)
        Ein, okin = energy(uin, lv, cfg)
        err = abs(Ein - Eprev) / max(1.0, abs(Eprev))
        rec["chain_err"] = max(rec["chain_err"], err)
        if not in_LA(uin, lv, cfg)[0]:
            rec["chain_ok"] = False
        relm = ~fixed_mask(uin, lv, cfg)
        if n == 0:
            rel0 = relm
        r = cfg["r_band_factor"] * max(levels[n + 1].spacing)
        tl = time.time()
        passes = changes = 0
        bsz = []
        ucur = uin
        for rep in range(cfg["n_expand"] + 1):
            B = band(ucur, lv.spacing, r)
            bsz.append(int(B.sum()))
            unew, inf = run_ogr(ucur, lv, cfg, relm & B, mode, threads, verify)
            passes += inf["passes"]; changes += inf["changes"]
            ch = unew != ucur
            layer = B & ndi.binary_dilation(~B, ST26)
            ucur = unew
            if not (ch & layer).any() or rep == cfg["n_expand"]:
                break
            r *= 2.0
            rec["expand"] += 1
        u = ucur
        Eprev = inf["E"]
        rec["per_level"].append({"n": n, "N": lv.N, "band": int(np.mean(bsz)), "passes": passes, "changes": changes,
                                 "time": time.time() - tl, "E": inf["E"], "stop": inf["stop"]})
    # шаг 4
    lv = levels[0]
    if rel0 is None:
        rel0 = rel
    u, inf = run_ogr(u, lv, cfg, rel0, mode, threads, verify)
    rec["final"] = {"passes": inf["passes"], "changes": inf["changes"], "time": inf["time"], "stop": inf["stop"],
                    "E": inf["E"], "dE_err": inf["dE_err"], "monotone": inf["monotone"]}
    rec["time"] = time.time() - t0
    rec["E"] = inf["E"]
    return u, rec
