"""Решение задачи (2.43) алгоритмом 4.1 (ядро og_exp8) и величины теорем 2.5, 4.4 для критериев раздела 5.1.

- solve: начальное приближение (подраздел 4.1.2) и алгоритм 4.1;
- margins: запасы стационарности m_i (4.13) без изменения разметки;
- delta_apr: Δ_апр(I, I') (2.50) по двум представлениям;
- beta_i: величины (4.14).
"""
import numpy as np
from numba import njit

import og8_core as C
from og8_core import _ncc_change, simple_point
import data8 as d8
import exp8 as X8

CFG = dict(X8.CFG)


def graph(spacing):
    return d8.heart_graph(spacing, CFG["lam_con"])


def theta_field(P):
    U = 1.0 - P.max(0)
    sp = np.sort(P, 0)
    q = sp[-1] - sp[-2]
    return CFG["theta0"] + CFG["thetaU"] * (1.0 - U) + CFG["thetaq"] * q          # (4.9)


def fixed_mask(u0, P):
    U = 1.0 - P.max(0)
    fixed = np.zeros(u0.shape, bool)
    for k in range(P.shape[0]):
        fixed |= (u0 == k) & (P[k] >= CFG["tauP"]) & (U <= CFG["tauU"])            # (4.2)
    return fixed


def init(D, W, g, lam):
    """Шаги 1-2 подраздела 4.1.2: û - минимум стоимости (4.1), ũ - восстановление допустимости."""
    uhat = D.argmin(0).astype(np.int64)
    ut = d8.restore(D, g)
    ok = ut is not None and X8.in_LA(ut, g, D, W, lam)[0]
    return uhat, ut, ok


def solve(D, W, P, g, lam, u0=None, fixed=None):
    """Алгоритм 4.1 из u0 (по умолчанию - восстановление допустимости). Возвращает (u, E, ok, fixed)."""
    if u0 is None:
        u0 = d8.restore(D, g)
        if u0 is None or not X8.in_LA(u0, g, D, W, lam)[0]:
            return None, np.inf, False, None
    if fixed is None:
        fixed = fixed_mask(u0, P)
    u, info = X8.run_ogr(u0, g, D, W, P, CFG, lam, fixed=fixed)
    E, _, _ = X8.energy(u, g, D, W, lam)
    return u, E, info["stop"] == "стационарность", fixed


def energy(u, D, W, g, lam):
    return X8.energy(u, g, D, W, lam)[0]


def delta_apr(D, W, D2, W2, lam, Amax, Lam=0.0):
    """Δ_апр (2.50) по двум представлениям; каждое ребро один раз (половина смещений)."""
    s = float(np.abs(D - D2).max(0).sum())
    e = 0.0
    for o, off in enumerate(C.OFFS):
        if tuple(off) < (0, 0, 0):
            continue
        e += float(np.abs(W[o] - W2[o]).max(0).sum())
    return s + (lam * Amax + Lam) * e


def beta_field(D, W, D2, W2, lam, Amax, Lam=0.0):
    """β_i (4.14) для всех вокселей (W[o] - веса рёбер (i, i + s_o), обе ориентации хранятся)."""
    b = 2.0 * np.abs(D - D2).max(0)
    s = np.zeros(D.shape[1:])
    for o in range(26):
        s += np.abs(W[o] - W2[o]).max(0)
    return b + 2.0 * (lam * Amax + Lam) * s


def margins(u, D, W, theta, g, lam, rel_mask):
    """m_i (4.13) для вокселей области уточнения; вне её - +inf."""
    K = g.K
    n = u.shape
    ncc = X8.ncc_all(u, K)
    gam = C.adj_counts(u, C.OFFS, g.adjoff, K)
    cnt = np.zeros((n[1], n[2], K), np.int64)
    N = u.size
    stamp = np.zeros(1, np.int64); mark = np.zeros(N, np.int64)
    owner = np.zeros(N, np.int64); queue = np.zeros(N, np.int64)
    order = np.arange(N).reshape(n)[rel_mask].astype(np.int64)
    m = np.full(N, np.inf)
    _margins(u.astype(np.int64).copy(), order, D, W, C.OFFS, lam, g.A, g.F, g.rel, g.adjoff, g.adjreq,
             g.wcon, g.lam_con, ncc, gam, g.ordflag, g.presence, cnt, g.topo, theta, C.POS, C.ADJ26,
             C.ADJ6, C.IN18, C.FACE, stamp, mark, owner, queue, m)
    return m.reshape(n)


@njit(cache=True)
def _margins(u, order, D, W, OFFS, lam, A, F, rel, adjoff, adjreq, wcon, lam_con, ncc, gam,
             ordflag, presence, cnt, topo, theta, POS, ADJ26, ADJ6, IN18, FACE,
             stamp, mark, owner, queue, mout):
    """Те же приращения и проверки допустимости, что в og8_core.ogr_pass, без принятия изменений:
    m_i = min{ΔE_i(u_i -> b) + ϑ_i: (i, b) допустимо}."""
    nx, ny, nz = u.shape
    K = D.shape[0]
    nset = topo.shape[0]
    dE = np.empty(K)
    blk = np.zeros(27, dtype=np.bool_)
    cand = np.zeros(K, dtype=np.bool_)
    for t in range(order.shape[0]):
        v = order[t]
        x = v // (ny * nz); r = v % (ny * nz); y = r // nz; z = r % nz
        a = u[x, y, z]
        for k in range(K):
            cand[k] = False
        cand[0] = True
        for o in range(26):
            X, Y, Z = x + OFFS[o, 0], y + OFFS[o, 1], z + OFFS[o, 2]
            if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                continue
            cand[u[X, Y, Z]] = True
        cand[a] = False
        dca = 0
        if lam_con > 0.0 and wcon[a] > 0.0:
            dca = _ncc_change(u, x, y, z, a, True, OFFS, POS, ADJ26, stamp, mark, owner, queue)
        for b in range(K):
            dE[b] = np.inf
            if not cand[b]:
                continue
            s = D[b, x, y, z] - D[a, x, y, z]
            for o in range(26):
                X, Y, Z = x + OFFS[o, 0], y + OFFS[o, 1], z + OFFS[o, 2]
                if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                    continue
                c = u[X, Y, Z]
                if c != b and not (rel[o] and F[b, c]):
                    s += lam * A[b, c] * 0.5 * (W[o, b, x, y, z] + W[o, c, x, y, z])
                if c != a and not (rel[o] and F[a, c]):
                    s -= lam * A[a, c] * 0.5 * (W[o, a, x, y, z] + W[o, c, x, y, z])
            if lam_con > 0.0:
                if wcon[a] > 0.0:
                    s += lam_con * wcon[a] * (max(0, ncc[a] + dca - 1) - max(0, ncc[a] - 1))
                if wcon[b] > 0.0:
                    db = _ncc_change(u, x, y, z, b, False, OFFS, POS, ADJ26, stamp, mark, owner, queue)
                    s += lam_con * wcon[b] * (max(0, ncc[b] + db - 1) - max(0, ncc[b] - 1))
            dE[b] = s
        best_ok = np.inf
        while True:
            bb = -1
            best = np.inf
            for b in range(K):
                if dE[b] < best:
                    best = dE[b]; bb = b
            if bb < 0:
                break
            b = bb
            dE[b] = np.inf
            feas = True
            for o in range(26):
                if not rel[o]:
                    continue
                X, Y, Z = x + OFFS[o, 0], y + OFFS[o, 1], z + OFFS[o, 2]
                if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                    c = 0
                else:
                    c = u[X, Y, Z]
                if F[b, c]:
                    feas = False
                    break
            if feas and ordflag:
                if x > 0 and u[x - 1, y, z] > b:
                    feas = False
                if x < nx - 1 and u[x + 1, y, z] < b:
                    feas = False
            if feas and presence and cnt[y, z, a] == 1:
                feas = False
            if feas and adjreq.any():
                for o in range(26):
                    if not adjoff[o]:
                        continue
                    X, Y, Z = x + OFFS[o, 0], y + OFFS[o, 1], z + OFFS[o, 2]
                    if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                        continue
                    c = u[X, Y, Z]
                    if c != a:
                        gam[a, c] -= 1; gam[c, a] -= 1
                    if c != b:
                        gam[b, c] += 1; gam[c, b] += 1
                for k in range(K):
                    for l in range(k + 1, K):
                        if adjreq[k, l] and gam[k, l] < 1:
                            feas = False
                for o in range(26):
                    if not adjoff[o]:
                        continue
                    X, Y, Z = x + OFFS[o, 0], y + OFFS[o, 1], z + OFFS[o, 2]
                    if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                        continue
                    c = u[X, Y, Z]
                    if c != a:
                        gam[a, c] += 1; gam[c, a] += 1
                    if c != b:
                        gam[b, c] -= 1; gam[c, b] -= 1
            if feas:
                for si in range(nset):
                    if topo[si, a] == topo[si, b]:
                        continue
                    for p in range(27):
                        X, Y, Z = x + POS[p, 0], y + POS[p, 1], z + POS[p, 2]
                        if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                            blk[p] = False
                        else:
                            blk[p] = topo[si, u[X, Y, Z]]
                    if not simple_point(blk, ADJ26, ADJ6, IN18, FACE):
                        feas = False
                        break
            if feas:
                best_ok = best
                break
        mout[v] = best_ok + theta[x, y, z]
    return 0
