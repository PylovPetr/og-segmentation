"""og_exp13b: гибрид с запасным начальным приближением и с жёсткой связностью классов (рабочие процессы)."""
import traceback

import numpy as np

import exp8 as X8
import hyb11 as Hb
import ogr10 as O
import stcore12 as S12
from core13 import lcc

KEYS = ("n_viol", "ncc_LV", "ncc_MYO", "ncc_RV", "pair", "adj_LV", "adj_RV", "miss")


def _put(out, tag, u, d):
    q = Hb.quality(u, d["gt"], d["spacing"])
    v = Hb.violations(u, d["spacing"])
    out.update({f"{tag}_{k}": x for k, x in q.items()})
    out.update({f"{tag}_{k}": v[k] for k in KEYS})


def task13(d):
    try:
        sp, th, roi, gt = d["spacing"], d["theta"], d["roi"], d["gt"]
        shape = gt.shape
        out = {"id": d["id"], "dataset": d["dataset"], "vendor": d["vendor"], "part": d["part"]}
        un = d["u_net"].astype(np.int64)
        _put(out, "net", un, d)
        ul = lcc(un)
        _put(out, "lcc", ul, d)
        if roi is None:
            out["roi_empty"] = 1
            return out
        In, yb = d["In"], d["ybar"]
        g = O.graph(sp)
        D, W = Hb.rep(In, yb, sp, th[0], th[1])
        lam = th[2]
        u, E, stat, fixed = O.solve(D, W, yb, g, lam)
        out["hyb_init_ok"] = int(u is not None)
        # запасное начальное приближение: сеть + наибольшая компонента в Ω_ROI, если она в L_A
        src = "restore"
        if u is None:
            u0 = ul[roi]
            if X8.in_LA(u0, g, D, W, lam)[0]:
                u, E, stat, fixed = O.solve(D, W, yb, g, lam, u0=u0)
                src = "lcc"
            else:
                src = "none"
        out["fb_src"] = src
        if u is None:
            uh = np.zeros(shape, np.int64)
            out["fb_ok"] = 0
            _put(out, "hyb", uh, d)
            for t in ("hyb_lcc", "hyb_cc"):
                _put(out, t, ul, d)
                out[f"{t}_fallback_net"] = 1
            return out
        out["fb_ok"] = 1
        uh = Hb.embed(u, roi, shape)
        _put(out, "hyb", uh, d)                       # гибрид с запасным начальным приближением
        _put(out, "hyb_lcc", lcc(uh), d)              # гибрид + наибольшая компонента (постобработка)
        # гибрид с жёсткой связностью: старт из наибольших компонент, изменения только в простых точках
        u1 = lcc(u)
        ok1 = bool(X8.in_LA(u1, g, D, W, lam)[0])
        out["cc_start_ok"] = int(ok1)
        if ok1:
            gT = S12.graph_t(g)
            fx = fixed & (u1 == u) if fixed is not None else None
            u2, info = X8.run_ogr(u1, gT, D, W, yb, O.CFG, lam, fixed=fx)
            out["cc_stationary"] = int(info["stop"] == "стационарность")
        else:
            u2 = u
        _put(out, "hyb_cc", Hb.embed(u2, roi, shape), d)
        return out
    except Exception:
        return {"error": traceback.format_exc(), "id": d.get("id")}
