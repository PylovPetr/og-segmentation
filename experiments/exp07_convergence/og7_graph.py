"""Граф анатомических отношений G_A (раздел 2.2) и производные величины для метода раздела 4.1.

Поддерживаются: жёсткая вложенность с допустимыми выходами W_kl, жёсткие смежность и раздельность,
жёсткий полный порядок вдоль оси (A-скан), топологические ограничения (2.31) на число компонент
масок и накопленных областей и на отсутствие полостей накопленных областей; мягкое ограничение
связности – слагаемое (2.41) с весами w_k. Мягкие отношения (2.40) в экспериментах не используются.
"""
import itertools
import math

import numpy as np

INF_CC = 10 ** 9


class Spec:
    def __init__(self, K, names, nest=(), adj=(), sep=(), order=None, topo=None, w_con=None,
                 rel="26", inplane_axis=2):
        """nest: (k, l, W) – жёсткая вложенность k ⊃ l с допустимыми выходами W;
        adj, sep: (k, l) – жёсткие смежность, раздельность;
        order: {'axis': m, 'chain': [k0, k1, ...]} – жёсткий полный порядок вдоль оси m;
        topo: {('M', k) | ('P', k): (cc_min, cc_max, no_cavities)};
        w_con: веса w_k слагаемого связности (2.41);
        rel: '26' – отношения по S_26 (запреты) и S_6 (смежность); 'inplane' – по смещениям в плоскости
        среза (ось inplane_axis – ось между срезами)."""
        self.K = K
        self.names = list(names)
        self.nest = [(k, l, tuple(W)) for k, l, W in nest]
        self.adj = [tuple(p) for p in adj]
        self.sep = [tuple(p) for p in sep]
        self.order = order
        self.topo = dict(topo or {})
        self.w_con = np.array(w_con if w_con is not None else [0.0] * K, dtype=np.float64)
        self.rel = rel
        self.inplane_axis = inplane_axis
        self._derive()

    # ------------------------------------------------------------------ производные
    def _derive(self):
        K = self.K
        R = np.zeros((K, K), dtype=bool)
        for k, l, _ in self.nest:
            R[k, l] = True
        # транзитивное замыкание (Уоршелл)
        for m in range(K):
            R = R | (R[:, m:m + 1] & R[m:m + 1, :])
        self.closure = R
        self.Cplus = [frozenset([k] + [l for l in range(K) if R[k, l]]) for k in range(K)]
        self.outer = [-1] * K
        for k, l, _ in self.nest:
            self.outer[l] = k
        Z = np.zeros((K, K), dtype=bool)
        for k, l, W in self.nest:                      # (2.26): C_l^+ × (C \ (C_k^+ ∪ W))
            for a in self.Cplus[l]:
                for b in range(K):
                    if b not in self.Cplus[k] and b not in W:
                        Z[a, b] = Z[b, a] = True
        for k, l in self.sep:
            Z[k, l] = Z[l, k] = True
        self.Z = Z
        self.adj_pairs = np.array(self.adj, dtype=np.int64).reshape(-1, 2)
        # множества для топологических ограничений и связности: битовые маски классов
        sets, cons = [], []
        for k in range(1, K):
            sets.append(1 << k)
            cons.append(self.topo.get(('M', k), (0, INF_CC, False)))
        for k in range(1, K):
            if len(self.Cplus[k]) > 1:
                sets.append(sum(1 << c for c in self.Cplus[k]))
                cons.append(self.topo.get(('P', k), (0, INF_CC, False)))
        self.sets = np.array(sets, dtype=np.int64)
        self.cc_min = np.array([c[0] for c in cons], dtype=np.int64)
        self.cc_max = np.array([c[1] for c in cons], dtype=np.int64)
        self.no_cav = np.array([bool(c[2]) for c in cons], dtype=np.bool_)
        # ограниченные множества: хотя бы одно из множеств допустимых значений отлично от Z>=0
        self.constrained = (self.cc_min > 0) | (self.cc_max < INF_CC) | self.no_cav
        # маска класса k – множество с индексом k-1; вес связности
        self.mask_set_of_class = np.array([-1] + list(range(K - 1)), dtype=np.int64)
        # порядок
        if self.order:
            rank = np.full(K, -1, dtype=np.int64)
            for r, k in enumerate(self.order['chain']):
                rank[k] = r
            self.order_rank = rank
            self.order_axis = int(self.order['axis'])
            self.present_every_line = np.zeros(K, dtype=np.bool_)
            for k in self.order.get('present', []):
                self.present_every_line[k] = True
        else:
            self.order_rank = np.full(K, -1, dtype=np.int64)
            self.order_axis = -1
            self.present_every_line = np.zeros(K, dtype=np.bool_)

    # ------------------------------------------------------------------ смещения
    def rel_offsets(self):
        """Смещения проверки запретов (S_отн) и смежности (S_отн ∩ S_6)."""
        full = [s for s in itertools.product((-1, 0, 1), repeat=3) if s != (0, 0, 0)]
        if self.rel == "inplane":
            m = self.inplane_axis
            rel = [s for s in full if s[m] == 0]
        else:
            rel = full
        adj = [s for s in rel if sum(abs(c) for c in s) == 1]
        return np.array(rel, dtype=np.int64), np.array(adj, dtype=np.int64)

    def is_tree(self):
        """Условие а) теоремы 2.4 (проверяются структурные условия)."""
        if self.order:
            return False
        cnt = [0] * self.K
        for k, l, _ in self.nest:
            cnt[l] += 1
        if any(c > 1 for c in cnt):
            return False
        for k, l in self.adj + self.sep:
            if 0 in (k, l):
                return False
        return True

    def is_layered(self):
        return bool(self.order) and not self.nest and len(self.order['chain']) == self.K


# ---------------------------------------------------------------------- графы объектов

def spec_acdc():
    """ACDC: 0 – фон, 1 – ПЖ, 2 – миокард ЛЖ, 3 – ЛЖ (метки набора).
    Миокард ЛЖ ⊃ ЛЖ с выходом в фон (неразмеченные ЛП и выводной тракт), смежности миокарда ЛЖ с ЛЖ
    и ПЖ, раздельность ЛЖ и ПЖ – жёсткие, по смещениям в плоскости среза; накопленная область миокарда
    ЛЖ связна и без полостей; связность ЛЖ, миокарда ЛЖ, ПЖ – мягкая (2.41), классы обязательные."""
    return Spec(4, ["фон", "ПЖ", "МЛЖ", "ЛЖ"], nest=[(2, 3, (0,))], adj=[(2, 3), (1, 2)], sep=[(1, 3)],
                topo={('M', 1): (1, INF_CC, False), ('M', 2): (1, INF_CC, False), ('M', 3): (1, INF_CC, False),
                      ('P', 2): (1, 1, True)},
                w_con=[0.0, 1.0, 1.0, 1.0], rel="inplane", inplane_axis=2)


def spec_acdc_k2():
    """ЛЖ / остальное без ограничений (сравнение с точным минимумом)."""
    return Spec(2, ["не ЛЖ", "ЛЖ"], topo={}, w_con=[0.0, 0.0], rel="26")


def spec_heart_phantom():
    return Spec(4, ["фон", "ПЖ", "МЛЖ", "ЛЖ"], nest=[(2, 3, ())], adj=[(2, 3), (1, 2)], sep=[(1, 3)],
                topo={('M', 1): (1, 1, False), ('M', 2): (1, 1, False), ('M', 3): (1, 1, False),
                      ('P', 2): (1, 1, True)}, w_con=[0.0] * 4, rel="26")


def spec_chain(K):
    """Цепочка вложенных оболочек 1 ⊃ 2 ⊃ … ⊃ K−1; смежность соседних; все классы связны,
    накопленные области без полостей."""
    nest = [(k, k + 1, ()) for k in range(1, K - 1)]
    adj = [(k, k + 1) for k in range(1, K - 1)]
    topo = {('M', k): (1, 1, False) for k in range(1, K)}
    for k in range(1, K - 1):
        topo[('P', k)] = (1, 1, True)
    return Spec(K, ["фон"] + [f"обол{k}" for k in range(1, K)], nest=nest, adj=adj, topo=topo,
                w_con=[0.0] * K, rel="26")


def spec_kidney():
    """Почка ⊃ опухоль, почка ⊃ киста, опухоль и киста раздельны."""
    return Spec(4, ["фон", "почка", "опухоль", "киста"], nest=[(1, 2, ()), (1, 3, ())], sep=[(2, 3)],
                topo={('M', 1): (1, 1, False), ('M', 2): (1, 1, False), ('M', 3): (1, 1, False),
                      ('P', 1): (1, 1, True)}, w_con=[0.0] * 4, rel="26")


def spec_layers(K, axis=2):
    """Строгий порядок 0 ≺ 1 ≺ … ≺ K−1 вдоль оси axis; слои 1..K−2 есть на каждом A-скане."""
    return Spec(K, [f"слой{k}" for k in range(K)],
                order={'axis': axis, 'chain': list(range(K)), 'present': list(range(1, K - 1))},
                topo={}, w_con=[0.0] * K, rel="26")
