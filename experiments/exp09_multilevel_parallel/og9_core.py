"""Вычислительное ядро к статье 9 (разделы 4.4–4.6 докторской диссертации).

- функционал (2.42): унарная часть, графовая часть с запретами пар классов на смещениях S_отн,
  мягкая связность (2.41), обязательная смежность, сохранение топологии (простая точка), порядок слоёв;
- веса рёбер: на исходном уровне вычисляются при обращении по (2.11), (2.12) (sigma_d = sigma_g = +inf),
  на грубых уровнях хранятся агрегированными по (4.41);
- алгоритм 4.1 (последовательный проход в заданном порядке) и алгоритм 4.4 (параллельная фаза а) по цвету (4.44)
  и последовательная фаза б)); обе схемы используют одни и те же функции вычисления приращений,
  поэтому при одинаковом порядке обхода дают побитово одинаковый результат (теорема 4.9, а));
- агрегирование весов и стоимостей (4.40), (4.41);
- двойственный подъём (4.27) и значение границы (4.25) (как в og_exp8) и продолжение двойственных
  переменных с грубого уровня (замечание 4.4).
Номера формул - по тексту докторской диссертации.
"""
import itertools
import math

import numpy as np
from numba import njit, prange

OFFS = np.array([s for s in itertools.product((-1, 0, 1), repeat=3) if s != (0, 0, 0)], dtype=np.int64)
POS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int64)   # блок 3x3x3, центр 13
OPP = np.array([int(np.where((OFFS == -OFFS[o]).all(1))[0][0]) for o in range(26)], dtype=np.int64)
# номер среди 13 «положительных» смещений (лексикографически больше нуля) или -1
OPOS = np.full(26, -1, dtype=np.int64)
_c = 0
for _o in range(26):
    if tuple(OFFS[_o]) > (0, 0, 0):
        OPOS[_o] = _c
        _c += 1
POSOFF = np.array([o for o in range(26) if OPOS[o] >= 0], dtype=np.int64)   # 13 смещений
# номер смещения по коду (dx+1)*9+(dy+1)*3+(dz+1)
CODE2OFF = np.full(27, -1, dtype=np.int64)
for _o in range(26):
    CODE2OFF[(OFFS[_o, 0] + 1) * 9 + (OFFS[_o, 1] + 1) * 3 + (OFFS[_o, 2] + 1)] = _o


def _adj(cond):
    m = np.zeros((27, 27), dtype=np.bool_)
    for p in range(27):
        for q in range(27):
            if p != q and p != 13 and q != 13 and cond(POS[p], POS[q]):
                m[p, q] = True
    return m


ADJ26 = _adj(lambda a, b: np.max(np.abs(a - b)) == 1)
ADJ6 = _adj(lambda a, b: np.sum(np.abs(a - b)) == 1)
IN18 = np.array([p != 13 and np.sum(np.abs(POS[p])) <= 2 for p in range(27)], dtype=np.bool_)
FACE = np.array([p for p in range(27) if np.sum(np.abs(POS[p])) == 1], dtype=np.int64)


class Graph:
    """Граф анатомических отношений в вычислительной форме.
    A - матрица совместимости (K x K); F - запрещённые пары (жёсткие вложенность и раздельность, следствие 2.2)
    на смещениях S_отн (rel[26]); adjoff - S_отн ∩ S_6; adj_pairs - жёсткая смежность;
    wcon[K], lam_con - мягкая связность (2.41); topo[n, K] - множества, топология которых сохраняется
    (изменения только в простых точках); ordflag/presence - порядок слоёв и наличие слоёв вдоль оси 0."""

    def __init__(self, K, A, F, rel, adj_pairs=(), wcon=None, lam_con=0.0, topo=None,
                 ordflag=False, presence=False, kind="", slice_axis=None):
        self.K = K
        self.A = np.asarray(A, dtype=np.float64)
        self.F = np.asarray(F, dtype=np.bool_)
        self.rel = np.asarray(rel, dtype=np.bool_)
        self.adjoff = self.rel & (np.abs(OFFS).sum(1) == 1)
        ap = np.zeros((K, K), dtype=np.bool_)
        for a, b in adj_pairs:
            ap[a, b] = ap[b, a] = True
        self.adjreq = ap
        self.adj_pairs = np.array(list(adj_pairs), dtype=np.int64).reshape(-1, 2)
        self.wcon = np.zeros(K) if wcon is None else np.asarray(wcon, dtype=np.float64)
        self.lam_con = float(lam_con)
        self.topo = np.zeros((0, K), dtype=np.bool_) if topo is None else np.asarray(topo, dtype=np.bool_)
        self.ordflag = bool(ordflag)
        self.presence = bool(presence)
        self.kind = kind
        self.slice_axis = slice_axis

    def lam_nl(self):
        """Λ_нл (4.46) для нелокальной части: мягкая связность (мягкой смежности и неполного порядка нет)."""
        if self.lam_con <= 0.0 or not (self.wcon > 0).any():
            return 0.0
        w = self.wcon
        return float(self.lam_con * max(w[a] + 7.0 * w[b] for a in range(self.K) for b in range(self.K) if a != b))


# ------------------------------------------------------------------ топология (как в og_exp8)

@njit(cache=True)
def _find(par, x):
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x


@njit(cache=True)
def simple_point(blk, ADJ26, ADJ6, IN18, FACE):
    """blk[27] - принадлежность множеству (центр не учитывается); пара связностей 26/6, числа (2.35)."""
    par = np.arange(27)
    n = 0
    for p in range(27):
        if p == 13 or not blk[p]:
            continue
        n += 1
        for q in range(p):
            if q != 13 and blk[q] and ADJ26[p, q]:
                rp = _find(par, p); rq = _find(par, q)
                if rp != rq:
                    par[rp] = rq
    if n == 0:
        return False
    roots = 0
    for p in range(27):
        if p != 13 and blk[p] and _find(par, p) == p:
            roots += 1
    if roots != 1:
        return False
    par2 = np.arange(27)
    for p in range(27):
        if not IN18[p] or blk[p]:
            continue
        for q in range(p):
            if IN18[q] and not blk[q] and ADJ6[p, q]:
                rp = _find(par2, p); rq = _find(par2, q)
                if rp != rq:
                    par2[rp] = rq
    seen = np.full(27, -1)
    cnt = 0
    for t in range(6):
        p = FACE[t]
        if blk[p]:
            continue
        r = _find(par2, p)
        dup = False
        for s in range(cnt):
            if seen[s] == r:
                dup = True
        if not dup:
            seen[cnt] = r
            cnt += 1
    return cnt == 1


@njit(cache=True)
def _local_groups(blk, ADJ26, rep):
    par = np.arange(27)
    for p in range(27):
        if p == 13 or not blk[p]:
            continue
        for q in range(p):
            if q != 13 and blk[q] and ADJ26[p, q]:
                rp = _find(par, p); rq = _find(par, q)
                if rp != rq:
                    par[rp] = rq
    g = 0
    for p in range(27):
        if p != 13 and blk[p] and _find(par, p) == p:
            rep[g] = p
            g += 1
    return g


@njit(cache=True)
def _count_global(u, cls, excl, seeds, ng, OFFS, stamp, mark, owner, queue):
    """Число различных 26-компонент множества {u == cls} без вокселя excl, содержащих seeds[:ng]."""
    nx, ny, nz = u.shape
    par = np.arange(ng)
    roots = ng
    stamp[0] += 1
    st = stamp[0]
    head = 0
    tail = 0
    for g in range(ng):
        s = seeds[g]
        if mark[s] == st:
            rg = _find(par, g); ro = _find(par, owner[s])
            if rg != ro:
                par[rg] = ro; roots -= 1
            continue
        mark[s] = st; owner[s] = g
        queue[tail] = s; tail += 1
    if roots == 1:
        return 1
    while head < tail:
        v = queue[head]; head += 1
        x = v // (ny * nz); r = v % (ny * nz); y = r // nz; z = r % nz
        gv = owner[v]
        for o in range(26):
            X = x + OFFS[o, 0]; Y = y + OFFS[o, 1]; Z = z + OFFS[o, 2]
            if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                continue
            w = (X * ny + Y) * nz + Z
            if w == excl or u[X, Y, Z] != cls:
                continue
            if mark[w] == st:
                ra = _find(par, gv); rb = _find(par, owner[w])
                if ra != rb:
                    par[ra] = rb
                    roots -= 1
                    if roots == 1:
                        return 1
            else:
                mark[w] = st; owner[w] = gv
                queue[tail] = w; tail += 1
    return roots


@njit(cache=True)
def _ncc_change(u, x, y, z, cls, removing, OFFS, POS, ADJ26, stamp, mark, owner, queue, stats):
    """Изменение N_cc маски класса cls при удалении (removing) или добавлении вокселя; stats[1] - число обходов."""
    nx, ny, nz = u.shape
    blk = np.zeros(27, dtype=np.bool_)
    for p in range(27):
        if p == 13:
            continue
        X = x + POS[p, 0]; Y = y + POS[p, 1]; Z = z + POS[p, 2]
        if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
            continue
        blk[p] = u[X, Y, Z] == cls
    rep = np.zeros(27, dtype=np.int64)
    g = _local_groups(blk, ADJ26, rep)
    if g == 0:
        return -1 if removing else 1
    if g == 1:
        return 0
    stats[1] += 1
    seeds = np.empty(g, dtype=np.int64)
    for k in range(g):
        p = rep[k]
        seeds[k] = ((x + POS[p, 0]) * ny + (y + POS[p, 1])) * nz + (z + POS[p, 2])
    excl = (x * ny + y) * nz + z
    m = _count_global(u, cls, excl, seeds, g, OFFS, stamp, mark, owner, queue)
    return m - 1 if removing else 1 - m


# ------------------------------------------------------------------ веса рёбер

@njit(cache=True, inline='always')
def wget(o, k, x, y, z, X, Y, Z, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm):
    """Класс-ориентированный вес ребра (i, i + s_o) для класса k: хранимый (уровни n >= 1, формула (4.41))
    или вычисляемый при обращении по (2.11), (2.12) (уровень 0, sigma_d = sigma_g = +inf)."""
    if stored:
        p = OPOS[o]
        if p >= 0:
            return float(Wst[p, k, x, y, z])
        return float(Wst[OPOS[OPP[o]], k, X, Y, Z])
    dI = float(I[x, y, z]) - float(I[X, Y, Z])
    dP = float(P[k, x, y, z]) - float(P[k, X, Y, Z])
    return math.exp(-(dI * dI) * isI - (dP * dP) * isP) * (1.0 + cU * (float(U[x, y, z]) + float(U[X, Y, Z]))) * nrm


@njit(cache=True, inline='always')
def _side(u, x, y, z, a, OFFS, lam, A, F, rel, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm):
    """Сумма графовых слагаемых рёбер вокселя при его метке a (запрещённые пары не входят)."""
    nx, ny, nz = u.shape
    s = 0.0
    for o in range(26):
        X = x + OFFS[o, 0]; Y = y + OFFS[o, 1]; Z = z + OFFS[o, 2]
        if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
            continue
        c = u[X, Y, Z]
        if c == a or (rel[o] and F[a, c]):
            continue
        wa = wget(o, a, x, y, z, X, Y, Z, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm)
        wc = wget(o, c, x, y, z, X, Y, Z, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm)
        s += lam * A[a, c] * 0.5 * (wa + wc)
    return s


@njit(cache=True)
def voxel_local(u, x, y, z, D, OFFS, POS, lam, A, F, rel, ordflag, presence, topo,
                stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm,
                ADJ26, ADJ6, IN18, FACE, dEl, feas, blk):
    """Локальная часть приращения ΔE^лок (лемма 4.8) и локальные условия а)-в) теоремы 2.2 для всех кандидатов (4.3).
    dEl[b] = inf для меток вне (4.3). Возвращает минимум ΔE^лок по кандидатам."""
    nx, ny, nz = u.shape
    K = D.shape[0]
    a = u[x, y, z]
    for k in range(K):
        dEl[k] = np.inf
        feas[k] = False
    cand = np.zeros(K, dtype=np.bool_)
    cand[0] = True
    for o in range(26):
        X = x + OFFS[o, 0]; Y = y + OFFS[o, 1]; Z = z + OFFS[o, 2]
        if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
            continue
        cand[u[X, Y, Z]] = True
    cand[a] = False
    sa = _side(u, x, y, z, a, OFFS, lam, A, F, rel, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm)
    best = np.inf
    for b in range(K):
        if not cand[b]:
            continue
        sb = _side(u, x, y, z, b, OFFS, lam, A, F, rel, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm)
        d = (float(D[b, x, y, z]) - float(D[a, x, y, z])) + (sb - sa)
        dEl[b] = d
        if d < best:
            best = d
        # условия а)-в) теоремы 2.2 (без г) - обязательной смежности)
        ok = True
        for o in range(26):
            if not rel[o]:
                continue
            X = x + OFFS[o, 0]; Y = y + OFFS[o, 1]; Z = z + OFFS[o, 2]
            if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                c = 0
            else:
                c = u[X, Y, Z]
            if F[b, c]:
                ok = False
                break
        if ok and ordflag:
            if x > 0 and u[x - 1, y, z] > b:
                ok = False
            if x < nx - 1 and u[x + 1, y, z] < b:
                ok = False
        if ok and presence:
            # класс a остаётся на прямой A-скана, если хотя бы один сосед вдоль оси 0 имеет метку a
            keep = (x > 0 and u[x - 1, y, z] == a) or (x < nx - 1 and u[x + 1, y, z] == a)
            if not keep:
                ok = False
        if ok:
            for si in range(topo.shape[0]):
                if topo[si, a] == topo[si, b]:
                    continue
                for p in range(27):
                    X = x + POS[p, 0]; Y = y + POS[p, 1]; Z = z + POS[p, 2]
                    if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                        blk[p] = False
                    else:
                        blk[p] = topo[si, u[X, Y, Z]]
                if not simple_point(blk, ADJ26, ADJ6, IN18, FACE):
                    ok = False
                    break
        feas[b] = ok
    return best


@njit(cache=True)
def voxel_decide(u, x, y, z, dEl, feas, theta, adjoff, adjreq, wcon, lam_con, ncc, gam,
                 OFFS, POS, ADJ26, stamp, mark, owner, queue, stats):
    """Нелокальная часть: приращение мягкой связности (2.41) по счётчикам N_cc, условие г) теоремы 2.2
    (обязательная смежность) по счётчикам gamma^6; выбор b* по (4.7), правило (4.8).
    stats: [0] принятых изменений, [1] обходов при пересчёте N_cc, [2] сумма принятых приращений."""
    nx, ny, nz = u.shape
    K = dEl.shape[0]
    a = u[x, y, z]
    dE = np.empty(K)
    dcb = np.zeros(K, dtype=np.int64)
    dca = 0
    if lam_con > 0.0 and wcon[a] > 0.0:
        dca = _ncc_change(u, x, y, z, a, True, OFFS, POS, ADJ26, stamp, mark, owner, queue, stats)
    for b in range(K):
        dE[b] = dEl[b]
        if dEl[b] == np.inf:
            continue
        s = dEl[b]
        if lam_con > 0.0:
            if wcon[a] > 0.0:
                s += lam_con * wcon[a] * (max(0, ncc[a] + dca - 1) - max(0, ncc[a] - 1))
            if wcon[b] > 0.0:
                db = _ncc_change(u, x, y, z, b, False, OFFS, POS, ADJ26, stamp, mark, owner, queue, stats)
                dcb[b] = db
                s += lam_con * wcon[b] * (max(0, ncc[b] + db - 1) - max(0, ncc[b] - 1))
        dE[b] = s
    anyadj = False
    for k in range(K):
        for l in range(K):
            if adjreq[k, l]:
                anyadj = True
    while True:
        bb = -1
        best = np.inf
        for b in range(K):
            if dE[b] < best:
                best = dE[b]; bb = b
        if bb < 0 or best > -theta:
            return 0
        b = bb
        dE[b] = np.inf
        if not feas[b]:
            continue
        ok = True
        if anyadj:
            for o in range(26):
                if not adjoff[o]:
                    continue
                X = x + OFFS[o, 0]; Y = y + OFFS[o, 1]; Z = z + OFFS[o, 2]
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
                        ok = False
            if not ok:
                for o in range(26):
                    if not adjoff[o]:
                        continue
                    X = x + OFFS[o, 0]; Y = y + OFFS[o, 1]; Z = z + OFFS[o, 2]
                    if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                        continue
                    c = u[X, Y, Z]
                    if c != a:
                        gam[a, c] += 1; gam[c, a] += 1
                    if c != b:
                        gam[b, c] -= 1; gam[c, b] -= 1
                continue
        stats[2] += best
        ncc[a] += dca
        ncc[b] += dcb[b]
        u[x, y, z] = b
        stats[0] += 1
        return 1


# ------------------------------------------------------------------ проходы

@njit(cache=True)
def seq_pass(u, order, D, theta, OFFS, POS, lam, A, F, rel, ordflag, presence, topo,
             stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm,
             adjoff, adjreq, wcon, lam_con, ncc, gam,
             ADJ26, ADJ6, IN18, FACE, stamp, mark, owner, queue, stats):
    """Проход алгоритма 4.1 по вокселям order в заданном порядке (изменения учитываются сразу)."""
    ny = u.shape[1]; nz = u.shape[2]
    K = D.shape[0]
    dEl = np.empty(K)
    feas = np.zeros(K, dtype=np.bool_)
    blk = np.zeros(27, dtype=np.bool_)
    for t in range(order.shape[0]):
        v = order[t]
        x = v // (ny * nz); r = v % (ny * nz); y = r // nz; z = r % nz
        voxel_local(u, x, y, z, D, OFFS, POS, lam, A, F, rel, ordflag, presence, topo,
                    stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm, ADJ26, ADJ6, IN18, FACE, dEl, feas, blk)
        voxel_decide(u, x, y, z, dEl, feas, theta[x, y, z], adjoff, adjreq, wcon, lam_con, ncc, gam,
                     OFFS, POS, ADJ26, stamp, mark, owner, queue, stats)
    return 0


@njit(cache=True, parallel=True)
def phase_a(u, vox, D, theta, lamnl, OFFS, POS, lam, A, F, rel, ordflag, presence, topo,
            stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm, ADJ26, ADJ6, IN18, FACE,
            dEl_all, feas_all, flag):
    """Параллельная фаза а) алгоритма 4.4 для вокселей vox одного цвета: ΔE^лок, условия а)-в), отбор (4.47)."""
    ny = u.shape[1]; nz = u.shape[2]
    K = D.shape[0]
    n = vox.shape[0]
    for t in prange(n):
        v = vox[t]
        x = v // (ny * nz); r = v % (ny * nz); y = r // nz; z = r % nz
        dEl = np.empty(K)
        feas = np.zeros(K, dtype=np.bool_)
        blk = np.zeros(27, dtype=np.bool_)
        best = voxel_local(u, x, y, z, D, OFFS, POS, lam, A, F, rel, ordflag, presence, topo,
                           stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm, ADJ26, ADJ6, IN18, FACE,
                           dEl, feas, blk)
        for k in range(K):
            dEl_all[t, k] = dEl[k]
            feas_all[t, k] = feas[k]
        flag[t] = best <= -theta[x, y, z] + lamnl
    return 0


@njit(cache=True)
def phase_b(u, vox, flag, dEl_all, feas_all, theta, adjoff, adjreq, wcon, lam_con, ncc, gam,
            OFFS, POS, ADJ26, stamp, mark, owner, queue, stats):
    """Последовательная фаза б) алгоритма 4.4: воксели списка L_c в порядке vox."""
    ny = u.shape[1]; nz = u.shape[2]
    for t in range(vox.shape[0]):
        if not flag[t]:
            continue
        stats[3] += 1
        v = vox[t]
        x = v // (ny * nz); r = v % (ny * nz); y = r // nz; z = r % nz
        voxel_decide(u, x, y, z, dEl_all[t], feas_all[t], theta[x, y, z], adjoff, adjreq, wcon, lam_con,
                     ncc, gam, OFFS, POS, ADJ26, stamp, mark, owner, queue, stats)
    return 0


# ------------------------------------------------------------------ функционал

@njit(cache=True)
def pair_energy(u, D, OFFS, lam, A, F, rel, ordflag, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm):
    """E_op + lam*E_gr (без бесконечных слагаемых) и признак отсутствия запрещённых пар и нарушений порядка."""
    nx, ny, nz = u.shape
    E = 0.0
    ok = True
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                a = u[x, y, z]
                E += float(D[a, x, y, z])
                for o in range(26):
                    if OPOS[o] < 0:
                        continue
                    X, Y, Z = x + OFFS[o, 0], y + OFFS[o, 1], z + OFFS[o, 2]
                    if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                        continue
                    b = u[X, Y, Z]
                    if ordflag and OFFS[o, 0] == 1 and OFFS[o, 1] == 0 and OFFS[o, 2] == 0 and b < a:
                        ok = False
                    if a == b:
                        continue
                    if rel[o] and F[a, b]:
                        ok = False
                        continue
                    wa = wget(o, a, x, y, z, X, Y, Z, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm)
                    wb = wget(o, b, x, y, z, X, Y, Z, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm)
                    E += lam * A[a, b] * 0.5 * (wa + wb)
    return E, ok


@njit(cache=True)
def adj_counts(u, OFFS, adjoff, K):
    nx, ny, nz = u.shape
    g = np.zeros((K, K), dtype=np.int64)
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                a = u[x, y, z]
                for o in range(26):
                    if not adjoff[o]:
                        continue
                    dx, dy, dz = OFFS[o, 0], OFFS[o, 1], OFFS[o, 2]
                    if dx < 0 or (dx == 0 and dy < 0) or (dx == 0 and dy == 0 and dz < 0):
                        continue
                    X, Y, Z = x + dx, y + dy, z + dz
                    if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                        continue
                    b = u[X, Y, Z]
                    if a != b:
                        g[a, b] += 1
                        g[b, a] += 1
    return g


# ------------------------------------------------------------------ огрубление (4.40), (4.41)

@njit(cache=True)
def aggregate_unary(D, P, io, cshape):
    """Суммы стоимостей и средние поля по блокам."""
    K, nx, ny, nz = D.shape
    cx, cy, cz = cshape
    Dc = np.zeros((K, cx, cy, cz))
    Pc = np.zeros((K, cx, cy, cz))
    cnt = np.zeros((cx, cy, cz))
    for x in range(nx):
        bx = x // io[0]
        for y in range(ny):
            by = y // io[1]
            for z in range(nz):
                bz = z // io[2]
                cnt[bx, by, bz] += 1.0
                for k in range(K):
                    Dc[k, bx, by, bz] += float(D[k, x, y, z])
                    Pc[k, bx, by, bz] += float(P[k, x, y, z])
    for k in range(K):
        for bx in range(cx):
            for by in range(cy):
                for bz in range(cz):
                    Pc[k, bx, by, bz] /= cnt[bx, by, bz]
    return Dc, Pc, cnt


@njit(cache=True)
def aggregate_weights(shape, K, io, cshape, OFFS, CODE2OFF,
                      stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm, Wc):
    """Wc[13, K, cx, cy, cz] += веса рёбер уровня n между блоками (каждое ребро один раз)."""
    nx, ny, nz = shape
    for x in range(nx):
        bx = x // io[0]
        for y in range(ny):
            by = y // io[1]
            for z in range(nz):
                bz = z // io[2]
                for o in range(26):
                    if OPOS[o] < 0:
                        continue
                    X = x + OFFS[o, 0]; Y = y + OFFS[o, 1]; Z = z + OFFS[o, 2]
                    if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                        continue
                    BX = X // io[0]; BY = Y // io[1]; BZ = Z // io[2]
                    if BX == bx and BY == by and BZ == bz:
                        continue
                    t = CODE2OFF[(BX - bx + 1) * 9 + (BY - by + 1) * 3 + (BZ - bz + 1)]
                    if OPOS[t] >= 0:
                        p = OPOS[t]; tx, ty, tz = bx, by, bz
                    else:
                        p = OPOS[OPP[t]]; tx, ty, tz = BX, BY, BZ
                    for k in range(K):
                        Wc[p, k, tx, ty, tz] += wget(o, k, x, y, z, X, Y, Z, stored, Wst, OPOS, OPP,
                                                     I, P, U, isI, isP, cU, nrm)
    return 0


# ------------------------------------------------------------------ двойственная граница (как в og_exp8)

@njit(cache=True)
def edge_list(shape, K, rel, OFFS, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm):
    """Рёбра 26-окрестности (каждое один раз), их веса по классам и признак S_отн."""
    nx, ny, nz = shape
    E = 0
    for o in range(26):
        if OPOS[o] < 0:
            continue
        E += max(0, nx - abs(OFFS[o, 0])) * max(0, ny - abs(OFFS[o, 1])) * max(0, nz - abs(OFFS[o, 2]))
    ei = np.empty(E, np.int64); ej = np.empty(E, np.int64)
    we = np.empty((E, K)); er = np.zeros(E, np.int64); eo = np.zeros(E, np.int64)
    t = 0
    for o in range(26):
        if OPOS[o] < 0:
            continue
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    X = x + OFFS[o, 0]; Y = y + OFFS[o, 1]; Z = z + OFFS[o, 2]
                    if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                        continue
                    ei[t] = (x * ny + y) * nz + z
                    ej[t] = (X * ny + Y) * nz + Z
                    for k in range(K):
                        we[t, k] = wget(o, k, x, y, z, X, Y, Z, stored, Wst, OPOS, OPP, I, P, U, isI, isP, cU, nrm)
                    er[t] = 1 if rel[o] else 0
                    t += 1
    return ei, ej, we, er, eo


@njit(cache=True)
def edge_index_map(shape, OFFS, OPOS):
    """eidx[13, nx, ny, nz] - номер ребра (i, i + s_p) в списке edge_list или -1."""
    nx, ny, nz = shape
    eidx = np.full((13, nx, ny, nz), -1, np.int64)
    t = 0
    for o in range(26):
        if OPOS[o] < 0:
            continue
        p = OPOS[o]
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    X = x + OFFS[o, 0]; Y = y + OFFS[o, 1]; Z = z + OFFS[o, 2]
                    if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                        continue
                    eidx[p, x, y, z] = t
                    t += 1
    return eidx


@njit(cache=True)
def prolong_dual(shape, io, OFFS, OPOS, OPP, CODE2OFF, ei, ej, we, dlc, ceidx, cwe, D, dl, th):
    """Продолжение двойственных переменных (замечание 4.4): для ребра уровня n между блоками
    p_{i'j'}(k) = p_{ij}(k) * w_{i'j'}^k / w_{ij}^k, внутри блоков - 0; th = D + сумма p по рёбрам."""
    nx, ny, nz = shape
    K = we.shape[1]
    E = ei.shape[0]
    for v in range(nx * ny * nz):
        x = v // (ny * nz); r = v % (ny * nz); y = r // nz; z = r % nz
        for k in range(K):
            th[v, k] = float(D[k, x, y, z])
    for e in range(E):
        i = ei[e]; j = ej[e]
        x = i // (ny * nz); r = i % (ny * nz); y = r // nz; z = r % nz
        X = j // (ny * nz); r = j % (ny * nz); Y = r // nz; Z = r % nz
        bx = x // io[0]; by = y // io[1]; bz = z // io[2]
        BX = X // io[0]; BY = Y // io[1]; BZ = Z // io[2]
        if bx == BX and by == BY and bz == BZ:
            for k in range(K):
                dl[e, 0, k] = 0.0; dl[e, 1, k] = 0.0
            continue
        t = CODE2OFF[(BX - bx + 1) * 9 + (BY - by + 1) * 3 + (BZ - bz + 1)]
        if OPOS[t] >= 0:
            ce = ceidx[OPOS[t], bx, by, bz]; si = 0; sj = 1
        else:
            ce = ceidx[OPOS[OPP[t]], BX, BY, BZ]; si = 1; sj = 0
        for k in range(K):
            f = we[e, k] / cwe[ce, k]
            dl[e, 0, k] = dlc[ce, si, k] * f
            dl[e, 1, k] = dlc[ce, sj, k] * f
            th[i, k] += dl[e, 0, k]
            th[j, k] += dl[e, 1, k]
    return 0


@njit(cache=True)
def dual_ascent(th, ei, ej, we, erel, lam, A, Fi, dl, sweeps, hist):
    """Обновления (4.27) по всем рёбрам, фиксированное число проходов (прямой и обратный порядок чередуются).
    hist[s] - E_lb после прохода s (после обновления рёберные минимумы равны нулю)."""
    N, K = th.shape
    E = ei.shape[0]
    ri = np.empty(K); rj = np.empty(K); ni = np.empty(K); nj = np.empty(K)
    the = np.empty((K, K))
    for sw in range(sweeps):
        for t in range(E):
            e = t if sw % 2 == 0 else E - 1 - t
            i = ei[e]; j = ej[e]
            for a in range(K):
                ri[a] = th[i, a] - dl[e, 0, a]
                rj[a] = th[j, a] - dl[e, 1, a]
            rl = erel[e] == 1
            for a in range(K):
                for b in range(K):
                    if a == b:
                        the[a, b] = 0.0
                    elif rl and Fi[a, b] == np.inf:
                        the[a, b] = np.inf
                    else:
                        the[a, b] = lam * A[a, b] * 0.5 * (we[e, a] + we[e, b])
            for a in range(K):
                m = np.inf
                for b in range(K):
                    vv = the[a, b] + rj[b]
                    if vv < m:
                        m = vv
                ni[a] = 0.5 * (m - ri[a])
            for b in range(K):
                m = np.inf
                for a in range(K):
                    vv = the[a, b] + ri[a]
                    if vv < m:
                        m = vv
                nj[b] = 0.5 * (m - rj[b])
            for a in range(K):
                dl[e, 0, a] = ni[a]; dl[e, 1, a] = nj[a]
                th[i, a] = ri[a] + ni[a]
                th[j, a] = rj[a] + nj[a]
        lb = 0.0
        for i in range(N):
            m = np.inf
            for a in range(K):
                if th[i, a] < m:
                    m = th[i, a]
            lb += m
        hist[sw] = lb
    return 0


@njit(cache=True)
def dual_value(th, ei, ej, we, erel, lam, A, F, dl):
    """Точное значение E_lb(p) (4.25) при произвольных двойственных переменных."""
    N, K = th.shape
    lb = 0.0
    for i in range(N):
        m = np.inf
        for a in range(K):
            if th[i, a] < m:
                m = th[i, a]
        lb += m
    for e in range(ei.shape[0]):
        m = np.inf
        for a in range(K):
            for b in range(K):
                if a == b:
                    c = 0.0
                elif erel[e] == 1 and F[a, b]:
                    continue
                else:
                    c = lam * A[a, b] * 0.5 * (we[e, a] + we[e, b])
                vv = c - dl[e, 0, a] - dl[e, 1, b]
                if vv < m:
                    m = vv
        lb += m
    return lb
