"""Задание одного кадра для og_exp13 (рабочие процессы, без PyTorch): все варианты hyb11.task_study
и постобработка выхода сети «наибольшая 26-компонента каждого класса» (стандартная постобработка nnU-Net)."""
import traceback

import numpy as np
from scipy import ndimage as ndi

import hyb11 as Hb

ST26 = np.ones((3, 3, 3), bool)


def lcc(u):
    """Оставить наибольшую 26-компоненту каждого класса, остальные компоненты - в фон."""
    v = u.copy()
    for k in (1, 2, 3):
        m = u == k
        if not m.any():
            continue
        lab, n = ndi.label(m, ST26)
        if n > 1:
            sz = np.bincount(lab.ravel())
            sz[0] = 0
            v[m & (lab != int(sz.argmax()))] = 0
    return v


def task13(d):
    try:
        out = Hb.task_study(d)
        for tag, key in (("lcc", "u_net"), ("lccl", "u_layer")):
            u = lcc(d[key].astype(np.int64))
            q = Hb.quality(u, d["gt"], d["spacing"])
            v = Hb.violations(u, d["spacing"])
            out.update({f"{tag}_{k}": x for k, x in q.items()})
            out.update({f"{tag}_{k}": v[k] for k in ("n_viol", "ncc_LV", "ncc_MYO", "ncc_RV", "pair", "adj_LV", "adj_RV", "miss")})
        for tag, key in (("net", "u_net"),):
            v = Hb.violations(d[key].astype(np.int64), d["spacing"])
            out.update({f"{tag}_{k}": v[k] for k in ("pair", "adj_LV", "adj_RV", "miss")})
        return out
    except Exception:
        return {"error": traceback.format_exc(), "id": d.get("id")}
