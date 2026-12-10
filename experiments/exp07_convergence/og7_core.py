"""Многоклассовый метод ОГР (раздел 4.1 докторской диссертации) – вычислительное ядро на numba.

Обозначения и номера формул – по тексту диссертации:
  (2.38)–(2.42) функционал E_OG, (2.45) приращение, (4.1)–(4.11) метод.
Решётка – массив (n1, n2, n3); метки вне области интереса считаются фоном (0).
"""
import itertools
import math

import numpy as np
from numba import njit

INF_CC = 10 ** 9
BIG = 1e300

# ------------------------------------------------------------------ смещения
HALF13 = [s for s in itertools.product((-1, 0, 1), repeat=3) if s > (0, 0, 0)]
FULL26 = HALF13 + [tuple(-c for c in s) for s in HALF13]
OFF26 = np.array(FULL26, dtype=np.int64)
# для смещения o: индекс в HALF13 и знак (+1: вес хранится в вокселе i, -1: в соседе j)
OFF_H = np.array(list(range(13)) * 2, dtype=np.int64)
OFF_SG = np.array([1] * 13 + [-1] * 13, dtype=np.int64)

# клетки куба 3x3x3: c = (d1+1)*9 + (d2+1)*3 + (d3+1), центр – 13
CELL = np.array([[c // 9 - 1, (c // 3) % 3 - 1, c % 3 - 1] for c in range(27)], dtype=np.int64)


def _cell_adj():
    a26 = np.full((27, 26), -1, dtype=np.int64)
    a6 = np.full((27, 6), -1, dtype=np.int64)
    n18 = np.zeros(27, dtype=np.bool_)
    for c in range(27):
        d = CELL[c]
        if c != 13 and np.abs(d).sum() <= 2:
            n18[c] = True
    for c in range(27):
        if c == 13:
            continue
        k6 = k26 = 0
        for e in range(27):
            if e == 13 or e == c:
                continue
            diff = np.abs(CELL[c] - CELL[e])
            if diff.max() == 1:
                a26[c, k26] = e; k26 += 1
            if diff.sum() == 1 and n18[c] and n18[e]:
                a6[c, k6] = e; k6 += 1
    six = np.array([c for c in range(27) if np.abs(CELL[c]).sum() == 1], dtype=np.int64)
    return a26, a6, n18, six


ADJ26C, ADJ6C, N18C, SIX = _cell_adj()


# ------------------------------------------------------------------ веса рёбер
def build_weights(I, P, spacing, sigma_d, sigma_I, sigma_g, sigma_P, mu_U, g=None):
    """Класс-ориентированные веса (2.11), (2.12) для 13 полусмещений: W[h, k, i] – вес ребра (i, i+s_h)."""
    from og_core import Edges, base_weights, class_weights
    K = P.shape[0]
    E = Edges(I.shape, spacing, 26)
    wb = base_weights(I, E, sigma_d=sigma_d, sigma_I=sigma_I, sigma_g=sigma_g, g=g)
    Wk = class_weights(wb, P, E, sigma_P=sigma_P, mu_U=mu_U)
    W = np.zeros((13, K) + I.shape)
    for st, (s, si, sj, d) in zip(Wk, E.items):
        h = HALF13.index(tuple(s))
        W[(h, slice(None)) + si] = st
    return W


# ------------------------------------------------------------------ вспомогательные функции numba
@njit(cache=True)
def _inside(x, y, z, n1, n2, n3):
    return 0 <= x < n1 and 0 <= y < n2 and 0 <= z < n3


@njit(cache=True)
def _lab(lab, x, y, z):
    n1, n2, n3 = lab.shape
    if 0 <= x < n1 and 0 <= y < n2 and 0 <= z < n3:
        return lab[x, y, z]
    return 0


@njit(cache=True)
def _edge_w(W, k, x, y, z, o, OFF26, OFF_H, OFF_SG):
    h = OFF_H[o]
    if OFF_SG[o] > 0:
        return W[h, k, x, y, z]
    return W[h, k, x + OFF26[o, 0], y + OFF26[o, 1], z + OFF26[o, 2]]


@njit(cache=True)
def _topo_numbers(lab, x, y, z, smask, CELL, ADJ26C, ADJ6C, N18C, SIX):
    """Топологические числа (2.35): T26 множества X \\ {i} в 26-окрестности и T̄6 дополнения в 18-окрестности."""
    inX = np.zeros(27, dtype=np.bool_)
    for c in range(27):
        if c == 13:
            continue
        l = _lab(lab, x + CELL[c, 0], y + CELL[c, 1], z + CELL[c, 2])
        inX[c] = (smask >> l) & 1 == 1
    comp = np.full(27, -1, dtype=np.int64)
    stack = np.empty(27, dtype=np.int64)
    t26 = 0
    for c in range(27):
        if c == 13 or not inX[c] or comp[c] >= 0:
            continue
        t26 += 1
        sp = 0; stack[sp] = c; sp += 1; comp[c] = t26
        while sp > 0:
            sp -= 1; e = stack[sp]
            for q in range(26):
                f = ADJ26C[e, q]
                if f < 0:
                    break
                if inX[f] and comp[f] < 0:
                    comp[f] = t26; stack[sp] = f; sp += 1
    comp[:] = -1
    t6 = 0
    for si in range(6):
        c = SIX[si]
        if inX[c] or comp[c] >= 0:
            continue
        t6 += 1
        sp = 0; stack[sp] = c; sp += 1; comp[c] = t6
        while sp > 0:
            sp -= 1; e = stack[sp]
            for q in range(6):
                f = ADJ6C[e, q]
                if f < 0:
                    break
                if N18C[f] and (not inX[f]) and comp[f] < 0:
                    comp[f] = t6; stack[sp] = f; sp += 1
    return t26, t6


@njit(cache=True)
def _count_cc(lab, smask, want_cav, buf, mark):
    """Число 26-компонент множества {lab ∈ smask} и (при want_cav) число полостей (2.29):
    6-компонент дополнения в области интереса, не пересекающих граничный слой."""
    n1, n2, n3 = lab.shape
    mark[:] = 0
    ncc = 0
    for x in range(n1):
        for y in range(n2):
            for z in range(n3):
                if mark[x, y, z] != 0 or ((smask >> lab[x, y, z]) & 1) == 0:
                    continue
                ncc += 1
                sp = 0
                buf[sp, 0] = x; buf[sp, 1] = y; buf[sp, 2] = z; sp += 1
                mark[x, y, z] = 1
                while sp > 0:
                    sp -= 1
                    a = buf[sp, 0]; b = buf[sp, 1]; c = buf[sp, 2]
                    for dx in range(-1, 2):
                        for dy in range(-1, 2):
                            for dz in range(-1, 2):
                                u = a + dx; v = b + dy; w = c + dz
                                if 0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3:
                                    if mark[u, v, w] == 0 and ((smask >> lab[u, v, w]) & 1) == 1:
                                        mark[u, v, w] = 1
                                        buf[sp, 0] = u; buf[sp, 1] = v; buf[sp, 2] = w; sp += 1
    ncav = 0
    if want_cav:
        for x in range(n1):
            for y in range(n2):
                for z in range(n3):
                    if mark[x, y, z] != 0:
                        continue
                    touches = False
                    sp = 0
                    buf[sp, 0] = x; buf[sp, 1] = y; buf[sp, 2] = z; sp += 1
                    mark[x, y, z] = 2
                    while sp > 0:
                        sp -= 1
                        a = buf[sp, 0]; b = buf[sp, 1]; c = buf[sp, 2]
                        if a == 0 or b == 0 or c == 0 or a == n1 - 1 or b == n2 - 1 or c == n3 - 1:
                            touches = True
                        for q in range(6):
                            u = a; v = b; w = c
                            if q == 0: u -= 1
                            elif q == 1: u += 1
                            elif q == 2: v -= 1
                            elif q == 3: v += 1
                            elif q == 4: w -= 1
                            else: w += 1
                            if 0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3:
                                if mark[u, v, w] == 0 and ((smask >> lab[u, v, w]) & 1) == 0:
                                    mark[u, v, w] = 2
                                    buf[sp, 0] = u; buf[sp, 1] = v; buf[sp, 2] = w; sp += 1
                    if not touches:
                        ncav += 1
    return ncc, ncav



@njit(cache=True)
def _groups(lab, x, y, z, smask, in_set, vis, stamp, buf):
    """Число различных компонент, которым принадлежат локальные компоненты окрестности вокселя i,
    после исключения i. in_set=True: множество X = {lab ∈ smask}, 26-связность, локальные компоненты
    X ∩ N26(i); in_set=False: дополнение X в области интереса, 6-связность, локальные 6-компоненты
    дополнения в N18(i), содержащие 6-соседа i. Обход ведётся одновременно из всех локальных компонент
    (очередь FIFO) и прекращается, когда активна не более чем одна группа (для дополнения – когда все
    группы достигли граничного слоя или исчерпаны).
    Возвращает (g, closed): g – число различных компонент (для дополнения – включая компоненту,
    достигшую граничного слоя), closed – есть ли компонента дополнения, не достигшая граничного слоя."""
    n1, n2, n3 = lab.shape
    N = n1 * n2 * n3
    inX = np.zeros(27, dtype=np.bool_)
    valid = np.zeros(27, dtype=np.bool_)
    for c in range(27):
        if c == 13:
            continue
        u = x + CELL[c, 0]; v = y + CELL[c, 1]; w = z + CELL[c, 2]
        if 0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3:
            valid[c] = True
            inX[c] = ((smask >> lab[u, v, w]) & 1) == 1
    comp = np.full(27, -1, dtype=np.int64)
    st = np.empty(27, dtype=np.int64)
    ng = 0
    if in_set:
        for c in range(27):
            if c == 13 or not inX[c] or comp[c] >= 0:
                continue
            sp = 0; st[sp] = c; sp += 1; comp[c] = ng
            while sp > 0:
                sp -= 1; e = st[sp]
                for q in range(26):
                    f = ADJ26C[e, q]
                    if f < 0:
                        break
                    if inX[f] and comp[f] < 0:
                        comp[f] = ng; st[sp] = f; sp += 1
            ng += 1
        if ng <= 1:
            return ng, False
    else:
        for si in range(6):
            c = SIX[si]
            if (not valid[c]) or inX[c] or comp[c] >= 0:
                continue
            sp = 0; st[sp] = c; sp += 1; comp[c] = ng
            while sp > 0:
                sp -= 1; e = st[sp]
                for q in range(6):
                    f = ADJ6C[e, q]
                    if f < 0:
                        break
                    if valid[f] and N18C[f] and (not inX[f]) and comp[f] < 0:
                        comp[f] = ng; st[sp] = f; sp += 1
            ng += 1
        if ng == 0:
            return 0, False
    parent = np.arange(ng + 1)            # индекс ng – группа «граничный слой»
    pending = np.zeros(ng, dtype=np.int64)
    head = 0
    tail = 0
    base = stamp * 32
    vis[x, y, z] = base + 31
    for c in range(27):
        if comp[c] < 0:
            continue
        u = x + CELL[c, 0]; v = y + CELL[c, 1]; w = z + CELL[c, 2]
        vis[u, v, w] = base + comp[c]
        buf[tail % N, 0] = u; buf[tail % N, 1] = v; buf[tail % N, 2] = w; tail += 1
        pending[comp[c]] += 1
    nsteps = 0
    seen = np.zeros(ng + 1, dtype=np.bool_)
    while head < tail:
        if nsteps % 16 == 0:
            alive = 0
            seen[:] = False
            for gq in range(ng):
                if pending[gq] > 0:
                    r = gq
                    while parent[r] != r:
                        r = parent[r]
                    if r != ng and not seen[r]:
                        seen[r] = True; alive += 1
            if in_set and alive <= 1:
                break
            if (not in_set) and alive == 0:
                break
        nsteps += 1
        a = buf[head % N, 0]; b = buf[head % N, 1]; c3 = buf[head % N, 2]; head += 1
        g0 = vis[a, b, c3] - base
        pending[g0] -= 1
        r0 = g0
        while parent[r0] != r0:
            r0 = parent[r0]
        if not in_set:
            if a == 0 or b == 0 or c3 == 0 or a == n1 - 1 or b == n2 - 1 or c3 == n3 - 1:
                if r0 != ng:
                    parent[r0] = ng
                    r0 = ng
            if r0 == ng:
                continue
        for o in range(26):
            if (not in_set) and abs(OFF26[o, 0]) + abs(OFF26[o, 1]) + abs(OFF26[o, 2]) != 1:
                continue
            u = a + OFF26[o, 0]; v = b + OFF26[o, 1]; w = c3 + OFF26[o, 2]
            if not (0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3):
                continue
            inside = ((smask >> lab[u, v, w]) & 1) == 1
            if inside != in_set:
                continue
            vv = vis[u, v, w]
            if vv >= base and vv < base + 32:
                g1 = vv - base
                if g1 == 31:
                    continue
                r1 = g1
                while parent[r1] != r1:
                    r1 = parent[r1]
                if r1 != r0:
                    if r1 == ng:
                        parent[r0] = ng
                        r0 = ng
                    else:
                        parent[r1] = r0
                continue
            vis[u, v, w] = base + g0
            buf[tail % N, 0] = u; buf[tail % N, 1] = v; buf[tail % N, 2] = w; tail += 1
            pending[g0] += 1
    roots = np.zeros(ng + 1, dtype=np.bool_)
    for gq in range(ng):
        r = gq
        while parent[r] != r:
            r = parent[r]
        roots[r] = True
    g = 0
    closed = False
    for r in range(ng):
        if roots[r]:
            g += 1
            closed = True
    if roots[ng]:
        g += 1
    return g, closed


# ------------------------------------------------------------------ состояние разметки
# st_i[0] – число локальных обходов (_groups), st_i[1] – метка обхода (stamp)

@njit(cache=True)
def _bnd(x, y, z, n1, n2, n3):
    return x == 0 or y == 0 or z == 0 or x == n1 - 1 or y == n2 - 1 or z == n3 - 1


@njit(cache=True)
def _ncc_after(lab, x, y, z, smask, a, b, n_old, vis, st_i, buf):
    """N_cc множества {lab ∈ smask} после замены a → b в вокселе i (точно): по T26 локально,
    при T26 ≥ 2 – многоисточниковым обходом _groups."""
    ina = (smask >> a) & 1
    inb = (smask >> b) & 1
    if ina == inb:
        return n_old
    t26, t6 = _topo_numbers(lab, x, y, z, smask, CELL, ADJ26C, ADJ6C, N18C, SIX)
    if t26 == 0:
        return n_old - 1 if ina == 1 else n_old + 1
    if t26 == 1:
        return n_old
    st_i[1] += 1; st_i[0] += 1
    g, _ = _groups(lab, x, y, z, smask, True, vis, st_i[1], buf)
    if ina == 1:
        return n_old + (g - 1)
    return n_old - (g - 1)


@njit(cache=True)
def init_state(lab, K, ADJ, sets, wcon):
    n1, n2, n3 = lab.shape
    counts = np.zeros(K, dtype=np.int64)
    gamma6 = np.zeros((K, K), dtype=np.int64)
    for x in range(n1):
        for y in range(n2):
            for z in range(n3):
                a = lab[x, y, z]
                counts[a] += 1
                for q in range(ADJ.shape[0]):
                    u = x + ADJ[q, 0]; v = y + ADJ[q, 1]; w = z + ADJ[q, 2]
                    if 0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3:
                        b = lab[u, v, w]
                        if a != b:
                            gamma6[a, b] += 1       # контакт {i, j}: в [a, b] из i и в [b, a] из j
    nS = sets.shape[0]
    setcnt = np.zeros(nS, dtype=np.int64)
    setncc = np.zeros(nS, dtype=np.int64)
    buf = np.empty((n1 * n2 * n3 + 1, 3), dtype=np.int64)
    mark = np.zeros((n1, n2, n3), dtype=np.int8)
    for s in range(nS):
        for k in range(K):
            if (sets[s] >> k) & 1:
                setcnt[s] += counts[k]
        setncc[s], _ = _count_cc(lab, sets[s], False, buf, mark)
    vis = np.zeros((n1, n2, n3), dtype=np.int64)
    st_i = np.zeros(2, dtype=np.int64)
    return counts, gamma6, setcnt, setncc, buf, vis, st_i


# ------------------------------------------------------------------ функционал
@njit(cache=True)
def energy_full(lab, D, W, A, lam_gr, wcon, setncc):
    """E_OG (2.42): унарная часть + λ_gr·графовая часть (2.39) + Σ_k w_k max(0, N_cc(M_k) − 1) (2.41).
    wcon уже включает λ_con; маска класса k – множество с индексом k − 1."""
    n1, n2, n3 = lab.shape
    un = 0.0
    gr = 0.0
    for x in range(n1):
        for y in range(n2):
            for z in range(n3):
                a = lab[x, y, z]
                un += D[a, x, y, z]
                for h in range(13):
                    u = x + OFF26[h, 0]; v = y + OFF26[h, 1]; w = z + OFF26[h, 2]
                    if 0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3:
                        b = lab[u, v, w]
                        if a != b:
                            gr += A[a, b] * 0.5 * (W[h, a, x, y, z] + W[h, b, x, y, z])
    con = 0.0
    for k in range(1, wcon.shape[0]):
        if wcon[k] > 0 and setncc[k - 1] > 1:
            con += wcon[k] * (setncc[k - 1] - 1)
    return un + lam_gr * gr + con, un, gr


@njit(cache=True)
def _dgraph(lab, W, A, x, y, z, a, b, n1, n2, n3):
    """Изменение графовой части (2.39) при замене метки вокселя a → b (без множителя λ_gr)."""
    dg = 0.0
    for o in range(26):
        u = x + OFF26[o, 0]; v = y + OFF26[o, 1]; w = z + OFF26[o, 2]
        if 0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3:
            l = lab[u, v, w]
            wa = _edge_w(W, a, x, y, z, o, OFF26, OFF_H, OFF_SG)
            wb = _edge_w(W, b, x, y, z, o, OFF26, OFF_H, OFF_SG)
            wl = _edge_w(W, l, x, y, z, o, OFF26, OFF_H, OFF_SG)
            if b != l:
                dg += A[b, l] * 0.5 * (wb + wl)
            if a != l:
                dg -= A[a, l] * 0.5 * (wa + wl)
    return dg


@njit(cache=True)
def delta_E(lab, D, W, A, lam_gr, wcon, setncc, x, y, z, a, b, vis, st_i, buf):
    """Точное приращение (2.45) функционала E_OG при a → b."""
    n1, n2, n3 = lab.shape
    dE = D[b, x, y, z] - D[a, x, y, z] + lam_gr * _dgraph(lab, W, A, x, y, z, a, b, n1, n2, n3)
    for k in (a, b):
        if k > 0 and wcon[k] > 0:
            n0 = setncc[k - 1]
            nn = _ncc_after(lab, x, y, z, 1 << k, a, b, n0, vis, st_i, buf)
            dE += wcon[k] * (max(0, nn - 1) - max(0, n0 - 1))
    return dE


# ------------------------------------------------------------------ допустимость изменения
@njit(cache=True)
def admissible(lab, x, y, z, a, b, Z, REL, ADJ, adj_pairs, gamma6, counts, sets, setcnt, setncc, cc_min, cc_max,
               no_cav, constrained, order_rank, order_axis, present, vis, st_i, buf):
    """Точное решение о допустимости u^{i→b} ∈ L_A (подраздел 4.1.3): условия б)–г) теоремы 2.2,
    условие а) – для ограниченных затрагиваемых множеств (лемма 4.2); для непростых точек дескрипторы
    пересчитываются точно (прямая проверка)."""
    n1, n2, n3 = lab.shape
    # б) запрещённые пары на смещениях S_отн
    for q in range(REL.shape[0]):
        u = x + REL[q, 0]; v = y + REL[q, 1]; w = z + REL[q, 2]
        if 0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3:
            if Z[b, lab[u, v, w]]:
                return False
    # в) полный строгий порядок вдоль оси (лемма 2.6) и присутствие слоёв на A-скане
    if order_axis >= 0:
        ex = 1 if order_axis == 0 else 0
        ey = 1 if order_axis == 1 else 0
        ez = 1 if order_axis == 2 else 0
        lo_in = _inside(x - ex, y - ey, z - ez, n1, n2, n3)
        hi_in = _inside(x + ex, y + ey, z + ez, n1, n2, n3)
        la = lab[x - ex, y - ey, z - ez] if lo_in else -1
        lb = lab[x + ex, y + ey, z + ez] if hi_in else -1
        if lo_in and order_rank[la] > order_rank[b]:
            return False
        if hi_in and order_rank[b] > order_rank[lb]:
            return False
        if present[a] and la != a and lb != a:
            return False
    # г) жёсткая смежность по счётчикам γ^6 (смещения S_отн ∩ S_6)
    for p in range(adj_pairs.shape[0]):
        k = adj_pairs[p, 0]; l = adj_pairs[p, 1]
        g = gamma6[k, l]
        for q in range(ADJ.shape[0]):
            u = x + ADJ[q, 0]; v = y + ADJ[q, 1]; w = z + ADJ[q, 2]
            if 0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3:
                lj = lab[u, v, w]
                if (a == k and lj == l) or (a == l and lj == k):
                    g -= 1
                if (b == k and lj == l) or (b == l and lj == k):
                    g += 1
        ck = counts[k] - (1 if a == k else 0) + (1 if b == k else 0)
        cl = counts[l] - (1 if a == l else 0) + (1 if b == l else 0)
        if ck > 0 and cl > 0 and g < 1:
            return False
    # а) топологические ограничения (2.31) ограниченных затрагиваемых множеств
    for s in range(sets.shape[0]):
        m = sets[s]
        ina = (m >> a) & 1
        inb = (m >> b) & 1
        if ina == inb or not constrained[s]:
            continue
        newc = setcnt[s] - ina + inb
        if newc == 0:
            if cc_min[s] >= 1:
                return False
            continue
        t26, t6 = _topo_numbers(lab, x, y, z, m, CELL, ADJ26C, ADJ6C, N18C, SIX)
        if t26 == 1 and t6 == 1:
            continue                                        # простая точка (утверждение 2.9)
        if not (cc_max[s] >= INF_CC and cc_min[s] <= 1):
            nn = _ncc_after(lab, x, y, z, m, a, b, setncc[s], vis, st_i, buf)
            if nn < cc_min[s] or nn > cc_max[s]:
                return False
        if no_cav[s]:
            onb = _bnd(x, y, z, n1, n2, n3)
            if ina == 1:              # воксель уходит в дополнение
                if (not onb) and t6 == 0:
                    return False      # изолированный воксель дополнения – новая полость
            else:                     # дополнение теряет воксель
                if onb or t6 >= 2:
                    st_i[1] += 1; st_i[0] += 1
                    g, closed = _groups(lab, x, y, z, m, False, vis, st_i[1], buf)
                    if closed:
                        return False
    return True


@njit(cache=True)
def _apply(lab, x, y, z, a, b, counts, gamma6, setcnt, setncc, sets, ADJ, vis, st_i, buf):
    n1, n2, n3 = lab.shape
    for s in range(sets.shape[0]):
        setncc[s] = _ncc_after(lab, x, y, z, sets[s], a, b, setncc[s], vis, st_i, buf)
    for q in range(ADJ.shape[0]):
        u = x + ADJ[q, 0]; v = y + ADJ[q, 1]; w = z + ADJ[q, 2]
        if 0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3:
            l = lab[u, v, w]
            if l != a:
                gamma6[a, l] -= 1; gamma6[l, a] -= 1
            if l != b:
                gamma6[b, l] += 1; gamma6[l, b] += 1
    counts[a] -= 1; counts[b] += 1
    for s in range(sets.shape[0]):
        setcnt[s] += -((sets[s] >> a) & 1) + ((sets[s] >> b) & 1)
    lab[x, y, z] = b


@njit(cache=True)
def _candidates(lab, x, y, z, a, cand):
    """Множество (4.3): метки 26-соседей (вне области – 0) и фон, кроме текущей."""
    nc = 0
    for o in range(-1, 26):
        l = 0 if o < 0 else _lab(lab, x + OFF26[o, 0], y + OFF26[o, 1], z + OFF26[o, 2])
        if l == a:
            continue
        dup = False
        for t in range(nc):
            if cand[t] == l:
                dup = True
        if not dup:
            cand[nc] = l
            nc += 1
    return nc


# ------------------------------------------------------------------ один проход метода
@njit(cache=True)
def run_pass(lab, rel_mask, control, D, W, A, lam_gr, wcon, theta, U, q, tau_R, rule, Dn, cW,
             Z, REL, ADJ, adj_pairs, sets, cc_min, cc_max, no_cav, constrained, order_rank, order_axis, present,
             counts, gamma6, setcnt, setncc, buf, vis, st_i, trace, tr_idx, tr_thr, tr_gap, tr_n, act_margin,
             order_lex):
    """Проход алгоритма 4.1. order_lex – обход только в лексикографическом порядке (без приоритетов). rule = 0 – правило (4.7), (4.8) по точному приращению (2.45);
    rule = 1 – правило [58]: нормированные стоимости (Dn, cW), выигрыш больше порога.
    Возвращает (число изменений, сумма истинных приращений, число принятых изменений с ΔE_OG > 0)."""
    n1, n2, n3 = lab.shape
    N = n1 * n2 * n3
    K = D.shape[0]
    idx = np.empty(N, dtype=np.int64)
    pri = np.empty(N, dtype=np.float64)
    m = 0
    for z in range(n3):                 # лексикографический порядок определения 2.11: ν3, ν2, ν1
        for y in range(n2):
            for x in range(n1):
                if not rel_mask[x, y, z]:
                    continue
                a = lab[x, y, z]
                ndiff = 0; nn = 0; bnd = False
                for o in range(26):
                    u = x + OFF26[o, 0]; v = y + OFF26[o, 1]; w = z + OFF26[o, 2]
                    if 0 <= u < n1 and 0 <= v < n2 and 0 <= w < n3:
                        nn += 1
                        if lab[u, v, w] != a:
                            ndiff += 1; bnd = True
                    elif a != 0:
                        bnd = True
                p = U[x, y, z] * (1.0 - q[x, y, z]) * (1.0 + (ndiff / nn if nn > 0 else 0.0))   # (4.5)
                li = (x * n2 + y) * n3 + z
                if not bnd:
                    mm = abs(p - tau_R)
                    if mm < act_margin[li]:
                        act_margin[li] = mm
                if control or bnd or p >= tau_R:                                                 # (4.6)
                    idx[m] = li
                    pri[m] = 0.0 if order_lex else -p
                    m += 1
    order = np.argsort(pri[:m], kind='mergesort')
    nch = 0
    sum_true = 0.0
    n_pos = 0
    cand = np.empty(K, dtype=np.int64)
    dEs = np.empty(K, dtype=np.float64)
    dTr = np.empty(K, dtype=np.float64)
    adm = np.empty(K, dtype=np.bool_)
    for r in range(m):
        li = idx[order[r]]
        x = li // (n2 * n3); y = (li // n3) % n2; z = li % n3
        a = lab[x, y, z]
        nc = _candidates(lab, x, y, z, a, cand)
        if nc == 0:
            continue
        for t in range(nc):
            b = cand[t]
            de = delta_E(lab, D, W, A, lam_gr, wcon, setncc, x, y, z, a, b, vis, st_i, buf)
            dTr[t] = de
            if rule == 0:
                dEs[t] = de
            else:
                dg = _dgraph(lab, W, A, x, y, z, a, b, n1, n2, n3)
                dcon = de - (D[b, x, y, z] - D[a, x, y, z]) - lam_gr * dg
                dEs[t] = Dn[b, x, y, z] - Dn[a, x, y, z] + lam_gr * cW * dg + dcon
        for t in range(1, nc):            # по возрастанию приращения, при равенстве – по номеру класса
            j = t
            while j > 0 and (dEs[j] < dEs[j - 1] or (dEs[j] == dEs[j - 1] and cand[j] < cand[j - 1])):
                tmp = dEs[j]; dEs[j] = dEs[j - 1]; dEs[j - 1] = tmp
                tmp = dTr[j]; dTr[j] = dTr[j - 1]; dTr[j - 1] = tmp
                ti = cand[j]; cand[j] = cand[j - 1]; cand[j - 1] = ti
                j -= 1
        th = theta[x, y, z]
        chosen = -1
        if trace:
            first = -1; second = -1
            for t in range(nc):
                adm[t] = admissible(lab, x, y, z, a, cand[t], Z, REL, ADJ, adj_pairs, gamma6, counts, sets,
                                    setcnt, setncc, cc_min, cc_max, no_cav, constrained, order_rank, order_axis,
                                    present, vis, st_i, buf)
                if adm[t]:
                    if first < 0:
                        first = t
                    elif second < 0:
                        second = t
            if first >= 0:
                if (rule == 0 and dEs[first] <= -th) or (rule == 1 and dEs[first] < -th):
                    chosen = first
            if first < 0:
                v1 = BIG; v2 = BIG
            elif chosen >= 0:
                v1 = -(dEs[first] + th)
                v2 = BIG
                if second >= 0:
                    v2 = dEs[second] - dEs[first]
            else:
                v1 = dEs[first] + th; v2 = BIG
            if v1 < tr_thr[li]:
                tr_thr[li] = v1
            if v2 < tr_gap[li]:
                tr_gap[li] = v2
            tr_idx[0] = tr_idx[0] * 6364136223846793005 + li + 1     # хеш последовательности решений
            tr_n[0] += 1
        else:
            for t in range(nc):
                if rule == 0 and dEs[t] > -th:
                    break
                if rule == 1 and dEs[t] >= -th:
                    break
                if admissible(lab, x, y, z, a, cand[t], Z, REL, ADJ, adj_pairs, gamma6, counts, sets,
                              setcnt, setncc, cc_min, cc_max, no_cav, constrained, order_rank, order_axis,
                              present, vis, st_i, buf):
                    chosen = t
                    break
        if chosen >= 0:
            b = cand[chosen]
            sum_true += dTr[chosen]
            if dTr[chosen] > 0:
                n_pos += 1
            _apply(lab, x, y, z, a, b, counts, gamma6, setcnt, setncc, sets, ADJ, vis, st_i, buf)
            nch += 1
    return nch, sum_true, n_pos


# ------------------------------------------------------------------ запасы стационарности (4.13)
@njit(cache=True)
def stationarity_margins(lab, rel_mask, D, W, A, lam_gr, wcon, theta, Z, REL, ADJ, adj_pairs, sets, cc_min,
                         cc_max, no_cav, constrained, order_rank, order_axis, present, counts, gamma6, setcnt,
                         setncc, buf, vis, st_i):
    """m_i = min по допустимым кандидатам (ΔE_i(u_i → b) + ϑ_i); +inf, если допустимых нет."""
    n1, n2, n3 = lab.shape
    K = D.shape[0]
    out = np.full((n1, n2, n3), np.inf)
    cand = np.empty(K, dtype=np.int64)
    for x in range(n1):
        for y in range(n2):
            for z in range(n3):
                if not rel_mask[x, y, z]:
                    continue
                a = lab[x, y, z]
                nc = _candidates(lab, x, y, z, a, cand)
                best = np.inf
                for t in range(nc):
                    b = cand[t]
                    de = delta_E(lab, D, W, A, lam_gr, wcon, setncc, x, y, z, a, b, vis, st_i, buf)
                    if de + theta[x, y, z] < best:
                        if admissible(lab, x, y, z, a, b, Z, REL, ADJ, adj_pairs, gamma6, counts, sets, setcnt,
                                      setncc, cc_min, cc_max, no_cav, constrained, order_rank, order_axis, present,
                                      vis, st_i, buf):
                            best = de + theta[x, y, z]
                out[x, y, z] = best
    return out
