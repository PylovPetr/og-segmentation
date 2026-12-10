"""Вычислительное ядро к статье 8 (раздел 4.3 докторской диссертации).

- функционал (2.42) с жёсткими запретами пар классов на смещениях S_отн, мягкой связностью (2.41),
  направленным порядком на парах E_A (слои);
- многоклассовый метод ОГР, алгоритм 4.1: точное приращение (2.45), кандидаты (4.3),
  допустимость (запрещённые пары, обязательная смежность, простая точка, порядок и наличие слоёв),
  порог (4.9), приоритеты (4.5), активное множество (4.6), контрольный проход;
- двойственная нижняя граница (4.25), блочно-координатный подъём (4.27);
- зазор (4.28) и его разложение (4.29), (4.32).
Номера формул - по тексту докторской диссертации.
"""
import itertools

import numpy as np
from numba import njit

OFFS = np.array([s for s in itertools.product((-1, 0, 1), repeat=3) if s != (0, 0, 0)], dtype=np.int64)
POS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int64)   # блок 3x3x3, центр 13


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
# номер смещения OFFS для позиции блока (центр - -1)
POS2OFF = np.full(27, -1, dtype=np.int64)
for _p in range(27):
    for _o in range(26):
        if tuple(POS[_p]) == tuple(OFFS[_o]):
            POS2OFF[_p] = _o
OPP = np.array([int(np.where((OFFS == -OFFS[o]).all(1))[0][0]) for o in range(26)], dtype=np.int64)


class Graph:
    """Параметры модели, общие для ядра.
    A - конечная часть матрицы совместимости (K x K), F - запрещённые пары (на смещениях S_отн),
    rel[26] - смещение входит в S_отн, adjoff[26] - смещение входит в S_отн ∩ S_6,
    adj_pairs - пары классов с жёсткой смежностью, wcon[K] - веса связности (мягкое слагаемое),
    topo[n, K] - множества классов с сохраняемой топологией (простая точка), ordflag/presence - слои."""

    def __init__(self, K, A, F, rel, adj_pairs=(), wcon=None, lam_con=0.0, topo=None,
                 ordflag=False, presence=False):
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


# ------------------------------------------------------------------ вспомогательные функции

@njit(cache=True)
def _find(par, x):
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x


@njit(cache=True)
def simple_point(blk, ADJ26, ADJ6, IN18, FACE):
    """blk[27] - принадлежность множеству (центр не учитывается); пара связностей 26/6."""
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
    """26-компоненты множества blk в N26*(центр); rep[g] - позиция-представитель группы g. Возвращает число групп."""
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
    """Число различных 26-компонент множества {u == cls} без вокселя excl, содержащих воксели seeds[:ng].
    Одновременный обход в ширину от всех затравок с объединением встретившихся групп; ранний выход."""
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
def _ncc_change(u, x, y, z, cls, removing, OFFS, POS, ADJ26, stamp, mark, owner, queue):
    """Изменение числа 26-компонент маски класса cls при удалении (removing) или добавлении вокселя."""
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
    seeds = np.empty(g, dtype=np.int64)
    for k in range(g):
        p = rep[k]
        seeds[k] = ((x + POS[p, 0]) * ny + (y + POS[p, 1])) * nz + (z + POS[p, 2])
    excl = (x * ny + y) * nz + z
    m = _count_global(u, cls, excl, seeds, g, OFFS, stamp, mark, owner, queue)
    return m - 1 if removing else 1 - m


# ------------------------------------------------------------------ функционал

@njit(cache=True)
def pair_energy(u, D, W, OFFS, lam, A, F, rel, ordflag):
    """E_op + lam*E_gr (попарная часть E_пар без бесконечных слагаемых) и признак отсутствия запрещённых пар."""
    nx, ny, nz = u.shape
    E = 0.0
    ok = True
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                a = u[x, y, z]
                E += D[a, x, y, z]
                for o in range(26):
                    dx, dy, dz = OFFS[o, 0], OFFS[o, 1], OFFS[o, 2]
                    if dx < 0 or (dx == 0 and dy < 0) or (dx == 0 and dy == 0 and dz < 0):
                        continue
                    X, Y, Z = x + dx, y + dy, z + dz
                    if X < 0 or Y < 0 or Z < 0 or X >= nx or Y >= ny or Z >= nz:
                        continue
                    b = u[X, Y, Z]
                    if ordflag and dx == 1 and dy == 0 and dz == 0 and b < a:
                        ok = False
                    if a == b:
                        continue
                    if rel[o] and F[a, b]:
                        ok = False
                        continue
                    E += lam * A[a, b] * 0.5 * (W[o, a, x, y, z] + W[o, b, x, y, z])
    return E, ok


@njit(cache=True)
def adj_counts(u, OFFS, adjoff, K):
    """gamma_kl^6 по смещениям S_отн ∩ S_6 (неупорядоченные пары)."""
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


# ------------------------------------------------------------------ один проход алгоритма 4.1

@njit(cache=True)
def ogr_pass(u, order, D, W, OFFS, lam, A, F, rel, adjoff, adjreq, wcon, lam_con, ncc, gam,
             ordflag, presence, cnt, topo, theta, POS, ADJ26, ADJ6, IN18, FACE,
             stamp, mark, owner, queue, stats):
    """Обработка вокселей order (линейные индексы) в заданном порядке; изменения сразу учитываются.
    stats: [0] принятых изменений, [1] прямых пересчётов N_cc (обход), [2] сумма принятых приращений."""
    nx, ny, nz = u.shape
    K = D.shape[0]
    nset = topo.shape[0]
    dE = np.empty(K)
    dcb = np.zeros(K, dtype=np.int64)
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
        # приращение слагаемого связности при удалении из M_a
        dca = 0
        if lam_con > 0.0 and wcon[a] > 0.0:
            dca = _ncc_change(u, x, y, z, a, True, OFFS, POS, ADJ26, stamp, mark, owner, queue)
            if dca != 0:
                stats[1] += 1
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
            dcb[b] = 0
            if lam_con > 0.0:
                if wcon[a] > 0.0:
                    na0 = ncc[a]; na1 = ncc[a] + dca
                    s += lam_con * wcon[a] * (max(0, na1 - 1) - max(0, na0 - 1))
                if wcon[b] > 0.0:
                    db = _ncc_change(u, x, y, z, b, False, OFFS, POS, ADJ26, stamp, mark, owner, queue)
                    if db != 0:
                        stats[1] += 1
                    dcb[b] = db
                    s += lam_con * wcon[b] * (max(0, ncc[b] + db - 1) - max(0, ncc[b] - 1))
            dE[b] = s
        while True:
            bb = -1
            best = np.inf
            for b in range(K):
                if dE[b] < best:
                    best = dE[b]; bb = b
            if bb < 0 or best > -theta[x, y, z]:
                break
            b = bb
            dE[b] = np.inf
            feas = True
            # запрещённые пары на смещениях S_отн (вне области - фон)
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
            # порядок и наличие слоёв на прямой A-скана (ось 0)
            if feas and ordflag:
                if x > 0 and u[x - 1, y, z] > b:
                    feas = False
                if x < nx - 1 and u[x + 1, y, z] < b:
                    feas = False
            if feas and presence and cnt[y, z, a] == 1:
                feas = False
            # обязательная смежность: gamma^6 по S_отн ∩ S_6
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
                # откат пробного изменения счётчиков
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
            # топология затрагиваемых множеств (простая точка, пара 26/6)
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
                stats[2] += best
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
                ncc[a] += dca
                ncc[b] += dcb[b]
                u[x, y, z] = b
                if presence:
                    cnt[y, z, a] -= 1
                    cnt[y, z, b] += 1
                stats[0] += 1
                break
    return 0


# ------------------------------------------------------------------ двойственная граница

@njit(cache=True, inline='always')
def _theta_e(e, a, b, we, erel, eord, lam, A, F):
    if eord[e] == 1 and b < a:
        return np.inf
    if a == b:
        return 0.0
    if erel[e] == 1 and F[a, b]:
        return np.inf
    return lam * A[a, b] * 0.5 * (we[e, a] + we[e, b])


@njit(cache=True)
def dual_ascent(th, ei, ej, we, erel, eord, lam, A, Fi, dl, max_sweeps, tol, hist):
    """Обновления (4.27) по всем рёбрам; th[N, K] - перепараметризованные унарные стоимости (4.24),
    dl[E, 2, K] - двойственные переменные p_ij, p_ji; Fi[a, b] = inf для запрещённых пар, иначе 0.
    Возвращает число проходов; hist - E_lb после проходов (после обновления (4.27) рёберные минимумы
    равны нулю, поэтому E_lb равна сумме минимумов унарных)."""
    N, K = th.shape
    E = ei.shape[0]
    ri = np.empty(K); rj = np.empty(K); ni = np.empty(K); nj = np.empty(K)
    the = np.empty((K, K))
    last = -np.inf
    stall = 0
    nsw = 0
    for sw in range(max_sweeps):
        for t in range(E):
            e = t if sw % 2 == 0 else E - 1 - t
            i = ei[e]; j = ej[e]
            for a in range(K):
                ri[a] = th[i, a] - dl[e, 0, a]
                rj[a] = th[j, a] - dl[e, 1, a]
            rl = erel[e] == 1
            od = eord[e] == 1
            for a in range(K):
                for b in range(K):
                    if od and b < a:
                        the[a, b] = np.inf
                    elif a == b:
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
        nsw = sw + 1
        if lb - last <= tol * max(1.0, abs(lb)):
            stall += 1
        else:
            stall = 0
        last = lb
        if stall >= 3:
            break
    return nsw


@njit(cache=True)
def dual_value_gap(th, ei, ej, we, erel, eord, lam, A, F, dl, ulab):
    """Точное значение E_lb(p) (4.25) и составляющие зазора: G_i (4.29) и G_ij, отнесённые к вокселям поровну.
    Возвращает (E_lb, sum G_i, sum G_ij, вектор G_i + половины G_ij)."""
    N, K = th.shape
    E = ei.shape[0]
    lb = 0.0
    g = np.zeros(N)
    sgi = 0.0
    sge = 0.0
    for i in range(N):
        m = np.inf
        for a in range(K):
            if th[i, a] < m:
                m = th[i, a]
        lb += m
        gi = th[i, ulab[i]] - m
        g[i] += gi
        sgi += gi
    for e in range(E):
        i = ei[e]; j = ej[e]
        m = np.inf
        vu = np.inf
        for a in range(K):
            for b in range(K):
                c = _theta_e(e, a, b, we, erel, eord, lam, A, F)
                if c == np.inf:
                    continue
                vv = c - dl[e, 0, a] - dl[e, 1, b]
                if vv < m:
                    m = vv
                if a == ulab[i] and b == ulab[j]:
                    vu = vv
        lb += m
        ge = vu - m
        sge += ge
        g[i] += 0.5 * ge
        g[j] += 0.5 * ge
    return lb, sgi, sge, g


@njit(cache=True)
def edge_agreement(th, ei, ej, we, erel, eord, lam, A, F, dl, ulab, tol):
    """Число рёбер, на которых пара меток ulab не минимизирует перепараметризованную стоимость (утверждение 4.3)."""
    E = ei.shape[0]
    K = th.shape[1]
    bad = 0
    for e in range(E):
        i = ei[e]; j = ej[e]
        m = np.inf
        vu = np.inf
        for a in range(K):
            for b in range(K):
                c = _theta_e(e, a, b, we, erel, eord, lam, A, F)
                if c == np.inf:
                    continue
                vv = c - dl[e, 0, a] - dl[e, 1, b]
                if vv < m:
                    m = vv
                if a == ulab[i] and b == ulab[j]:
                    vu = vv
        if vu - m > tol * max(1.0, abs(m)):
            bad += 1
    return bad
