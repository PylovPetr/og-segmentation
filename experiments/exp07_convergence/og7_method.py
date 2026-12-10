"""Многоклассовый метод ОГР (алгоритм 4.1): начальное приближение, проходы, правило остановки;
независимая проверка принадлежности классу L_A (утверждение 2.7) средствами scipy."""
import hashlib
import math

import numpy as np
from scipy import ndimage as ndi

import og7_core as C
from og7_graph import INF_CC

S26 = np.ones((3, 3, 3), dtype=bool)
S6 = ndi.generate_binary_structure(3, 1)


# ------------------------------------------------------------------ независимая проверка L_A
def check_LA(lab, spec, detail=False):
    """Принадлежность разметки классу L_A (2.34) – прямой подсчёт по определениям 2.4–2.6.
    Возвращает (bool, список нарушений)."""
    viol = []
    REL, ADJ = spec.rel_offsets()
    n = lab.shape
    def pairs(off):
        si, sj = [], []
        for d, c in zip(n, off):
            if c == 1:
                si.append(slice(0, d - 1)); sj.append(slice(1, d))
            elif c == -1:
                si.append(slice(1, d)); sj.append(slice(0, d - 1))
            else:
                si.append(slice(0, d)); sj.append(slice(0, d))
        return lab[tuple(si)], lab[tuple(sj)]
    # запрещённые пары (следствие 2.2) на S_отн
    for off in REL:
        a, b = pairs(off)
        bad = spec.Z[a, b]
        if bad.any():
            viol.append(("запрет", tuple(off), int(bad.sum())))
            if not detail:
                return False, viol
    # жёсткая смежность (2.22) на S_отн ∩ S_6
    cnt = np.bincount(lab.ravel(), minlength=spec.K)
    for k, l in spec.adj:
        if cnt[k] == 0 or cnt[l] == 0:
            continue
        g = 0
        for off in ADJ:
            a, b = pairs(off)
            g += int(((a == k) & (b == l)).sum())
        if g == 0:
            viol.append(("смежность", (k, l), 0))
    # порядок (2.24) – полный, по соседним вдоль оси (лемма 2.6); присутствие слоёв
    if spec.order:
        m = spec.order_axis
        r = spec.order_rank[lab]
        if (np.diff(r, axis=m) < 0).any():
            viol.append(("порядок", m, int((np.diff(r, axis=m) < 0).sum())))
        for k in np.where(spec.present_every_line)[0]:
            if not (lab == k).any(axis=m).all():
                viol.append(("присутствие слоя", int(k), 0))
    # топологические ограничения (2.31)
    for s in range(len(spec.sets)):
        if not spec.constrained[s]:
            continue
        X = ((spec.sets[s] >> lab) & 1).astype(bool)
        ncc = ndi.label(X, structure=S26)[1]
        if ncc < spec.cc_min[s] or ncc > spec.cc_max[s]:
            viol.append(("компоненты", int(spec.sets[s]), ncc))
        if spec.no_cav[s]:
            comp, nc = ndi.label(~X, structure=S6)
            if nc:
                border = np.zeros_like(X)
                border[[0, -1], :, :] = True; border[:, [0, -1], :] = True; border[:, :, [0, -1]] = True
                touching = set(np.unique(comp[border & ~X]).tolist())
                ncav = sum(1 for c in range(1, nc + 1) if c not in touching)
                if ncav:
                    viol.append(("полости", int(spec.sets[s]), ncav))
        if viol and not detail:
            return False, viol
    return len(viol) == 0, viol


def labels_hash(lab):
    return hashlib.sha256(np.ascontiguousarray(lab, dtype=np.int64).tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------ начальное приближение (подраздел 4.1.2)
def argmax_labels(P):
    """(4.1): класс с наибольшей принадлежностью, при равенстве – с наименьшим номером."""
    return np.argmax(P, axis=0).astype(np.int64)


def _components(X):
    lab_, n = ndi.label(X, structure=S26)
    return lab_, n


def restore(u, P, spec, n_rep=3):
    """Детерминированное восстановление допустимости: операции а)–в) подраздела 4.1.2."""
    u = u.copy()
    K = spec.K
    for _ in range(n_rep):
        # а) лишние компоненты масок, затем накопленных областей
        for s in range(len(spec.sets)):
            cmax = spec.cc_max[s]
            if cmax >= INF_CC:
                continue
            m = int(spec.sets[s])
            X = ((m >> u) & 1).astype(bool)
            comp, n = _components(X)
            if n <= cmax:
                continue
            classes = [k for k in range(K) if (m >> k) & 1]
            base = min(classes, key=lambda k: (0 if spec.Cplus[k] == frozenset(classes) else 1, k))
            score = ndi.sum(P[classes].sum(axis=0), comp, index=np.arange(1, n + 1))
            first = ndi.minimum(np.arange(u.size).reshape(u.shape, order='F'), comp, index=np.arange(1, n + 1))
            ordr = sorted(range(n), key=lambda c: (-score[c], first[c]))
            drop = [c + 1 for c in ordr[cmax:]]
            tgt = spec.outer[base] if spec.outer[base] >= 0 else 0
            u[np.isin(comp, drop)] = tgt
        # б) полости
        for s in range(len(spec.sets)):
            if not spec.no_cav[s]:
                continue
            m = int(spec.sets[s])
            X = ((m >> u) & 1).astype(bool)
            classes = [k for k in range(K) if (m >> k) & 1]
            base = min(classes, key=lambda k: (0 if spec.Cplus[k] == frozenset(classes) else 1, k))
            comp, nc = ndi.label(~X, structure=S6)
            border = np.zeros_like(X)
            border[[0, -1], :, :] = True; border[:, [0, -1], :] = True; border[:, :, [0, -1]] = True
            touching = set(np.unique(comp[border & ~X]).tolist())
            for c in range(1, nc + 1):
                if c not in touching:
                    u[comp == c] = base
        # в) запрещённые контакты: обход в лексикографическом порядке (ν3, ν2, ν1)
        REL, _ = spec.rel_offsets()
        n1, n2, n3 = u.shape
        changed = True
        guard = 0
        while changed and guard < 5:
            changed = False; guard += 1
            bad = np.zeros(u.shape, dtype=bool)
            for off in REL:
                sh = np.roll(u, shift=tuple(-o for o in off), axis=(0, 1, 2))
                valid = np.ones(u.shape, dtype=bool)
                for ax, o in enumerate(off):
                    if o == 1:
                        valid[(slice(None),) * ax + (slice(-1, None),)] = False
                    elif o == -1:
                        valid[(slice(None),) * ax + (slice(0, 1),)] = False
                bad |= valid & spec.Z[u, sh]
            pts = np.argwhere(bad)
            if len(pts) == 0:
                break
            key = pts[:, 2] * n1 * n2 + pts[:, 1] * n1 + pts[:, 0]
            for x, y, z in pts[np.argsort(key, kind='mergesort')]:
                for off in REL:
                    xx, yy, zz = x + off[0], y + off[1], z + off[2]
                    if not (0 <= xx < n1 and 0 <= yy < n2 and 0 <= zz < n3):
                        continue
                    a, b = u[x, y, z], u[xx, yy, zz]
                    if not spec.Z[a, b]:
                        continue
                    done = False
                    for k, l, W in spec.nest:
                        if a in spec.Cplus[l] and b not in spec.Cplus[k] and b not in W:
                            u[xx, yy, zz] = k; done = True; break
                        if b in spec.Cplus[l] and a not in spec.Cplus[k] and a not in W:
                            u[x, y, z] = k; done = True; break
                    if not done:                               # раздельность
                        if P[a, x, y, z] <= P[b, xx, yy, zz]:
                            u[x, y, z] = 0
                        else:
                            u[xx, yy, zz] = 0
                    changed = True
    return u


def witness(shape, spec):
    """Разметка-свидетель из доказательства теоремы 2.4 (древовидный граф – а), слоистый – б)).
    Оси теоремы 1, 2, 3 – оси массива 0, 1, 2 (для ACDC ось 2 – между срезами)."""
    K = spec.K
    u = np.zeros(shape, dtype=np.int64)
    if spec.is_layered():
        m = spec.order_axis
        chain = spec.order['chain']
        n = shape[m]
        if n < K:
            return None
        idx = np.minimum(np.arange(n), K - 1)
        sl = [None, None, None]; sl[m] = slice(None)
        u[:] = np.array(chain)[idx][tuple(sl)]
        return u
    if not spec.is_tree():
        return None
    children = {v: [] for v in range(K)}
    for k, l, _ in spec.nest:
        children[k].append(l)
    roots = [k for k in range(1, K) if spec.outer[k] < 0]
    children[0] = roots
    adj = set(tuple(sorted(p)) for p in spec.adj)

    def arrange(cs):
        """Пары паросочетания жёсткой смежности – подряд."""
        rest = list(cs); out = []
        while rest:
            c = rest.pop(0); out.append(c)
            mate = [d for d in rest if tuple(sorted((c, d))) in adj]
            if mate:
                rest.remove(mate[0]); out.append(mate[0])
        return out

    hk = {}
    def height(k):
        hk[k] = 1 + max([height(c) for c in children[k]], default=0)
        return hk[k]
    for r in roots:
        height(r)
    wk = {}
    def width(k):
        cs = arrange(children[k])
        if not cs:
            wk[k] = 1; return 1
        x = 1
        for i, c in enumerate(cs):
            x += width(c)
            if i + 1 < len(cs) and tuple(sorted((c, cs[i + 1]))) not in adj:
                x += 1
        wk[k] = x + 1
        return wk[k]
    for r in roots:
        width(r)
    hmax = max(hk.values())

    def paint(k, x0, y0, h_k):
        u[x0:x0 + wk[k], y0:y0 + 2 * h_k - 1, 0:h_k] = k
        x = x0 + 1
        cs = arrange(children[k])
        for i, c in enumerate(cs):
            hc = hk[c]
            paint(c, x, y0 + (h_k - hc), hc)
            x += wk[c]
            if i + 1 < len(cs) and tuple(sorted((c, cs[i + 1]))) not in adj:
                x += 1
    rs = arrange(roots)
    total = sum(wk[r] for r in rs) + sum(1 for i in range(len(rs) - 1)
                                         if tuple(sorted((rs[i], rs[i + 1]))) not in adj)
    if shape[0] < total or shape[1] < 2 * hmax - 1 or shape[2] < hmax:
        return None
    x = 0
    for i, r in enumerate(rs):
        paint(r, x, 0, hk[r])
        x += wk[r]
        if i + 1 < len(rs) and tuple(sorted((r, rs[i + 1]))) not in adj:
            x += 1
    return u



def _rel_neighbors_ok(allowed, REL):
    """Воксели, все соседи которых по смещениям S_отн (в области интереса) лежат в allowed."""
    ok = np.ones(allowed.shape, dtype=bool)
    n = allowed.shape
    for off in REL:
        si, sj = [], []
        for d, c in zip(n, off):
            if c == 1:
                si.append(slice(0, d - 1)); sj.append(slice(1, d))
            elif c == -1:
                si.append(slice(1, d)); sj.append(slice(0, d - 1))
            else:
                si.append(slice(0, d)); sj.append(slice(0, d))
        ok[tuple(si)] &= allowed[tuple(sj)]
    return ok


def _fill_cavities(X):
    comp, nc = ndi.label(~X, structure=S6)
    if nc == 0:
        return X
    border = np.zeros_like(X)
    border[[0, -1], :, :] = True; border[:, [0, -1], :] = True; border[:, :, [0, -1]] = True
    touching = np.unique(comp[border & ~X])
    keep = np.zeros(nc + 1, dtype=bool); keep[touching] = True; keep[0] = True
    return X | ~keep[comp]


def construct_tree(uh, P, spec, slice_axis=None):
    """Иерархическое построение для древовидного графа: от корневых классов к вложенным; область класса k –
    наибольшие по сумме P компоненты множества вокселей, отнесённых к C_k^+ по максимуму принадлежности среди
    классов C_p^+ внешнего класса p (для корневых – среди всех классов), лежащего в области внешнего класса и не имеющего
    по S_отн соседей, образующих запрещённую пару (2.26) с классами C_k^+; полости области заполняются."""
    K = spec.K
    REL, _ = spec.rel_offsets()
    u = np.zeros_like(uh)
    children = {v: [] for v in range(K)}
    Wof = {}
    for k, l, W in spec.nest:
        children[k].append(l); Wof[l] = set(W)
    children[0] = [k for k in range(1, K) if spec.outer[k] < 0]
    order = list(children[0])
    i = 0
    while i < len(order):
        order += children[order[i]]; i += 1
    sidx = {int(m): s for s, m in enumerate(spec.sets)}
    for k in order:
        p = spec.outer[k] if spec.outer[k] >= 0 else 0
        Ck = sorted(spec.Cplus[k])
        if p > 0:                                       # внутри внешнего класса p допустимы только классы C_p^+
            Cp = sorted(spec.Cplus[p])
            ur = np.asarray(Cp)[np.argmax(P[Cp], axis=0)]
        else:
            ur = uh
        cand = np.isin(ur, Ck) & (u == p)
        allowed = ~spec.Z[k][u]                         # нет запрещённых пар (2.26) с уже размещёнными классами
        cand &= _rel_neighbors_ok(allowed, REL)
        comp, n = ndi.label(cand, structure=S26)
        if n == 0:
            continue
        m = sum(1 << c for c in Ck)
        s = sidx.get(m, sidx.get(1 << k))
        cmax = int(spec.cc_max[s]) if s is not None and spec.cc_max[s] < INF_CC else n
        score = ndi.sum(P[Ck].sum(axis=0), comp, index=np.arange(1, n + 1))
        keep = np.argsort(-score, kind="mergesort")[:max(cmax, 1)] + 1
        R = np.isin(comp, keep)
        R = _fill_cavities(R)                           # острова внешнего класса внутри области – шум
        if slice_axis is not None and children[k]:
            # анизотропный объём: полость, не замкнутая в 3D из-за разрывов стенки между срезами,
            # заполняется по срезам (вложенные классы размещаются внутри стенки в каждом срезе)
            Rm = np.moveaxis(R, slice_axis, 0)
            Rm = np.stack([ndi.binary_fill_holes(sl) for sl in Rm])
            R = np.moveaxis(Rm, 0, slice_axis)
        R &= (u == p)
        u[R] = k
    return u


def construct_layers(P, spec):
    """Слоистый граф: на каждой прямой A-скана – монотонная последовательность классов цепочки с наименьшей
    суммой D = −ln P (динамическое программирование), классы из present встречаются на каждой прямой."""
    m = spec.order_axis
    chain = spec.order['chain']
    K = len(chain)
    C = -np.log(np.moveaxis(P[chain], 1 + m, -1) + 1e-12)       # (K, ..., n)
    C = np.moveaxis(C, 0, -1)                                    # (..., n, K)
    shp = C.shape[:-2]; n = C.shape[-2]
    C = C.reshape(-1, n, K)
    pres = spec.present_every_line[chain]
    # допустимые переходы j -> j' (j' >= j, все классы строго между – необязательные)
    T = np.zeros((K, K), dtype=bool)
    for j in range(K):
        for jj in range(j, K):
            T[j, jj] = not pres[j + 1:jj].any()
    start = np.array([not pres[:j].any() for j in range(K)])
    end = np.array([not pres[j + 1:].any() for j in range(K)])
    INF = 1e300
    V = np.where(start[None], C[:, 0], INF)
    back = np.zeros((C.shape[0], n, K), dtype=np.int64)
    for t in range(1, n):
        cand = np.where(T[None], V[:, :, None], INF)             # (L, j, j')
        bj = cand.argmin(axis=1)
        V = cand.min(axis=1) + C[:, t]
        back[:, t] = bj
    V = np.where(end[None], V, INF)
    seq = np.zeros((C.shape[0], n), dtype=np.int64)
    seq[:, -1] = V.argmin(axis=1)
    for t in range(n - 1, 0, -1):
        seq[:, t - 1] = back[np.arange(C.shape[0]), t, seq[:, t]]
    lab = np.array(chain)[seq].reshape(shp + (n,))
    return np.moveaxis(lab, -1, m)

def initial(P, spec, n_rep=3, slice_axis=None):
    """Подраздел 4.1.2: û, восстановление ũ, проверка; иначе разметка-свидетель."""
    uh = argmax_labels(P)
    ok, _ = check_LA(uh, spec)
    if ok:
        return uh, "максимум"
    if spec.is_layered():
        ut = construct_layers(P, spec)
    elif spec.is_tree():
        ut = construct_tree(uh, P, spec, slice_axis)
        if not check_LA(ut, spec)[0]:
            ut = restore(ut, P, spec, n_rep)
    else:
        ut = restore(uh, P, spec, n_rep)
    ok, _ = check_LA(ut, spec)
    if ok:
        return ut, "восстановление"
    w = witness(P.shape[1:], spec)
    if w is not None and check_LA(w, spec)[0]:
        return w, "свидетель"
    return None, "отказ"


# ------------------------------------------------------------------ метод
class Problem:
    """Данные задачи (2.43): поля, веса, параметры, граф."""

    def __init__(self, P, D, W, spec, cfg):
        self.P, self.D, self.W, self.spec, self.cfg = P, D, W, spec, cfg
        K = spec.K
        self.A = np.ones((K, K)) - np.eye(K)              # матрица совместимости Поттса
        srt = np.sort(P, axis=0)
        self.U = 1.0 - srt[-1]
        self.q = srt[-1] - srt[-2] if K > 1 else np.ones_like(self.U)
        self.theta = cfg["theta0"] + cfg["thetaU"] * (1.0 - self.U) + cfg["thetaq"] * self.q   # (4.9)
        self.wcon = cfg["lam_con"] * spec.w_con
        self.REL, self.ADJ = spec.rel_offsets()
        # нормированные стоимости [58] для правила Э2
        mn, mx = D.min(axis=0), D.max(axis=0)
        self.Dn = (D - mn) / (mx - mn + cfg["eps"])
        self.cW = 1.0 / (W.max() + cfg["eps"])

    def supports(self, u0):
        """(4.2): Ω_rel = Ω_ROI без опорных вокселей."""
        cfg = self.cfg
        Pu = np.take_along_axis(self.P, u0[None], 0)[0]
        st = (Pu >= cfg["tauP"]) & (self.U <= cfg["tauU"])
        return ~st

    def energy(self, u):
        """E_OG (2.42) с независимым подсчётом N_cc(M_k) средствами scipy."""
        ncc = np.zeros(len(self.spec.sets), dtype=np.int64)
        for k in range(1, self.spec.K):
            ncc[k - 1] = ndi.label(u == k, structure=S26)[1]
        return C.energy_full(u, self.D, self.W, self.A, self.cfg["lam_gr"], self.wcon, ncc)[0]


def run(pb, u0, rel_mask, rule=0, check_each_pass=False, trace=False, max_trace=None):
    """Алгоритм 4.1 с правилом остановки подраздела 4.1.6. Возвращает словарь результатов."""
    sp, cfg = pb.spec, pb.cfg
    lab = np.ascontiguousarray(u0, dtype=np.int64).copy()
    counts, gamma6, setcnt, setncc, buf, vis, st_i = C.init_state(lab, sp.K, pb.ADJ, sp.sets, pb.wcon)
    N = lab.size
    # траектория (теорема 4.3): по каждому вокселю – наименьшие запасы его решений, по всем – хеш порядка решений
    tr_idx = np.zeros(1, dtype=np.int64)
    tr_thr = np.full(N if trace else 1, C.BIG); tr_gap = np.full(N if trace else 1, C.BIG)
    tr_n = np.zeros(2, dtype=np.int64)
    act_margin = np.full(N, np.inf)
    pass_rows = []
    E = C.energy_full(lab, pb.D, pb.W, pb.A, cfg["lam_gr"], pb.wcon, setncc)[0]
    E0 = E
    t = 0
    control = False
    status = None
    n_total = 0; n_pos_total = 0
    inv_ok = True
    pass_bounds = []
    while True:
        nch, s_true, n_pos = C.run_pass(
            lab, rel_mask, control, pb.D, pb.W, pb.A, cfg["lam_gr"], pb.wcon, pb.theta, pb.U, pb.q, cfg["tauR"],
            rule, pb.Dn, pb.cW, sp.Z, pb.REL, pb.ADJ, sp.adj_pairs, sp.sets, sp.cc_min, sp.cc_max, sp.no_cav,
            sp.constrained, sp.order_rank, sp.order_axis, sp.present_every_line, counts, gamma6, setcnt,
            setncc, buf, vis, st_i, trace, tr_idx, tr_thr, tr_gap, tr_n, act_margin,
            cfg.get("order", "priority") == "lex")
        pass_bounds.append(int(tr_n[0]))
        E_new = C.energy_full(lab, pb.D, pb.W, pb.A, cfg["lam_gr"], pb.wcon, setncc)[0]
        dEr = (E - E_new) / (abs(E) + cfg["eps"])                                  # (4.11)
        dL = nch / N
        row = {"pass": t, "control": control, "changes": nch, "E": E_new, "dE_true_sum": s_true,
               "E_drop": E - E_new, "n_pos": n_pos}
        if check_each_pass:
            ok, v = check_LA(lab, sp)
            row["in_LA"] = ok
            inv_ok &= ok
        pass_rows.append(row)
        n_total += nch; n_pos_total += n_pos
        E = E_new
        if control and nch == 0:
            status = "стационарность"; break
        if t + 1 >= cfg["Nmax"]:
            status = "предел проходов"; break
        if (not control) and (nch == 0 or (dEr <= cfg["deltaE"] and dL <= cfg["deltaL"])):
            control = True
        else:
            control = False
        t += 1
    res = {"lab": lab, "E": E, "E0": E0, "T": t + 1, "status": status, "changes": n_total, "n_pos": n_pos_total,
           "n_direct": int(st_i[0]), "passes": pass_rows, "invariant": inv_ok, "setncc": setncc.copy()}
    if trace:
        res["trace"] = {"n": int(tr_n[0]), "hash": int(tr_idx[0]), "thr": tr_thr.copy(), "gap": tr_gap.copy(),
                        "overflow": False, "pass_bounds": pass_bounds,
                        "act_margin": act_margin.reshape(lab.shape).copy()}
    return res


def margins(pb, res, rel_mask):
    """m_i(u; P) для итоговой разметки (теорема 4.4)."""
    sp = pb.spec
    lab = res["lab"].copy()
    counts, gamma6, setcnt, setncc, buf, vis, st_i = C.init_state(lab, sp.K, pb.ADJ, sp.sets, pb.wcon)
    return C.stationarity_margins(lab, rel_mask, pb.D, pb.W, pb.A, pb.cfg["lam_gr"], pb.wcon, pb.theta, sp.Z,
                                  pb.REL, pb.ADJ, sp.adj_pairs, sp.sets, sp.cc_min, sp.cc_max, sp.no_cav,
                                  sp.constrained, sp.order_rank, sp.order_axis, sp.present_every_line, counts,
                                  gamma6, setcnt, setncc, buf, vis, st_i)
