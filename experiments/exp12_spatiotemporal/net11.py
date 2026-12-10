"""Нейронная часть гибридной модели (подраздел 5.3.4): двумерная U-Net, обучение через слой (5.20),
ансамбль из N_MC сетей (подраздел 5.4.1), применение к объёму."""
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import layer11 as Lr

K = 4


def device_auto(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.InstanceNorm2d(b, affine=True), nn.LeakyReLU(0.01),
                               nn.Conv2d(b, b, 3, padding=1), nn.InstanceNorm2d(b, affine=True), nn.LeakyReLU(0.01))

    def forward(self, x):
        return self.f(x)


class UNet(nn.Module):
    def __init__(self, base=16, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([Block(1, ch[0])] + [Block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([Block(2 * ch[i], ch[i]) for i in range(depth)])
        self.out = nn.Conv2d(ch[0], K, 1)
        self.depth = depth

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < self.depth:
                skips.append(x)
                x = Fn.max_pool2d(x, 2)
        for i in reversed(range(self.depth)):
            x = self.up[i](x)
            x = self.dec[i](torch.cat([x, skips[i]], 1))
        return self.out(x)


# ------------------------------------------------------------------ обучение

def _augment(x, y, gen):
    """x (B, 1, H, W) в [0, 1], y (B, H, W). Повороты на 90° и отражения, поворот ±15°, масштаб 0,85-1,15,
    гамма-преобразование, яркость/контраст, шум."""
    B = x.shape[0]
    dev = x.device
    xs, ys = [], []
    for b in range(B):
        k = int(torch.randint(4, (1,), generator=gen))
        xb, yb = torch.rot90(x[b], k, (1, 2)), torch.rot90(y[b], k, (0, 1))
        if torch.rand(1, generator=gen) < 0.5:
            xb, yb = torch.flip(xb, (2,)), torch.flip(yb, (1,))
        xs.append(xb); ys.append(yb)
    x, y = torch.stack(xs), torch.stack(ys)
    ang = (torch.rand(B, generator=gen) * 2 - 1) * math.radians(15)
    sc = 0.85 + 0.3 * torch.rand(B, generator=gen)
    th = torch.zeros(B, 2, 3)
    th[:, 0, 0] = torch.cos(ang) / sc; th[:, 0, 1] = -torch.sin(ang) / sc
    th[:, 1, 0] = torch.sin(ang) / sc; th[:, 1, 1] = torch.cos(ang) / sc
    grid = Fn.affine_grid(th.to(dev), x.shape, align_corners=False)
    x = Fn.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    y = Fn.grid_sample(y[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()
    gam = torch.exp((torch.rand(B, generator=gen) * 2 - 1) * math.log(1.5)).to(dev)
    x = x.clamp(0, 1) ** gam[:, None, None, None]
    a = (0.9 + 0.2 * torch.rand(B, generator=gen)).to(dev); c = ((torch.rand(B, generator=gen) - 0.5) * 0.1).to(dev)
    x = x * a[:, None, None, None] + c[:, None, None, None]
    s = (torch.rand(B, generator=gen) * 0.03).to(dev)
    x = x + s[:, None, None, None] * torch.randn(x.shape, generator=gen).to(dev)
    return x.clamp(0, 1), y


def _loss(yst, gt):
    ce = Fn.nll_loss(torch.log(yst.clamp_min(1e-8)), gt)
    oh = Fn.one_hot(gt, K).permute(0, 3, 1, 2).float()
    inter = (yst * oh).sum((0, 2, 3)); den = yst.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    dice = (2 * inter[1:] + 1) / (den[1:] + 1)
    return ce + (1 - dice.mean())


def train_member(X, Y, seed, cfg, dev, log, learn_lam=False):
    """X (N, H, W) - нормированные срезы, Y (N, H, W) - разметка. Обучение через слой (5.20) с обратным
    проходом (5.24). При learn_lam коэффициент λ слоя обучается с проекцией (5.26)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = UNet(cfg["base"]).to(dev)
    A = Lr.heart_A(cfg["a_forb"], dev)
    lam = torch.tensor(cfg["lam_layer"], device=dev, requires_grad=learn_lam)
    params = list(net.parameters()) + ([lam] if learn_lam else [])
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    steps = cfg["epochs"] * max(1, len(X) // cfg["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.1)
    Xt = torch.from_numpy(X); Yt = torch.from_numpy(Y)
    hist = []
    t0 = time.time()
    st = 0
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(len(X), generator=gen)
        tot, nb, fit, bit, nproj = 0.0, 0, 0, 0, 0
        for i in range(0, len(X) - cfg["batch"] + 1, cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            x, y = _augment(Xt[idx][:, None].to(dev), Yt[idx].to(dev), gen)
            z = net(x)
            P = torch.softmax(z, 1)
            op = Lr.Operator(x[:, 0], P.detach(), A, cfg["sigma_I_layer"], cfg["sigma_P_layer"], cfg["mu_U"])
            stt = {}
            yst = Lr.deq(Lr.cost(P), op, lam, cfg["T"], cfg["tol"], cfg["maxit"], cfg["btol"], cfg["bmaxit"], stt)
            loss = _loss(yst, y)
            opt.zero_grad()
            loss.backward()
            opt.step(); sched.step(); st += 1
            if learn_lam:
                with torch.no_grad():
                    lp = Lr.project_lam(float(lam), cfg["T"], A, cfg["LF_max"])
                    if lp < float(lam):
                        nproj += 1
                    lam.fill_(max(lp, 0.0))
            tot += float(loss.detach()); nb += 1; fit += stt.get("fwd_it", 0); bit += stt.get("bwd_it", 0)
        rec = {"member": seed, "epoch": ep + 1, "loss": tot / max(nb, 1), "fwd_it": fit / max(nb, 1),
               "bwd_it": bit / max(nb, 1), "lam": float(lam), "n_proj": nproj,
               "LF_bound": float(lam) * Lr.A_inf(A) / (2 * cfg["T"]), "time_s": time.time() - t0}
        hist.append(rec)
        log(f"  сеть {seed}: эпоха {ep + 1}/{cfg['epochs']}, потери {rec['loss']:.4f}, "
            f"итераций слоя {rec['fwd_it']:.1f}/{rec['bwd_it']:.1f}, λ = {rec['lam']:.4f}, {rec['time_s']:.0f} с")
    return net.cpu(), float(lam), hist


# ------------------------------------------------------------------ применение к объёму

@torch.no_grad()
def logits(nets, In, dev, bs=16):
    """In (H, W, Z) -> список логитов членов ансамбля, каждый (K, H, W, Z)."""
    x = torch.from_numpy(np.ascontiguousarray(np.moveaxis(In, 2, 0)))[:, None].to(dev)
    out = []
    for n in nets:
        n.eval()
        zs = [n(x[i:i + bs]) for i in range(0, x.shape[0], bs)]
        out.append(torch.cat(zs))
    return out          # (Z, K, H, W) на устройстве


@torch.no_grad()
def hybrid_fields(nets, In, dev, cfg, lam, want_members=True):
    """Поля гибридной модели для объёма: P^[τ], P̄, y*^[τ], ȳ (numpy (K, H, W, Z)) и показатели слоя.
    Оператор 𝔐 - по интенсивности и среднему полю сетей P̄, общий для членов ансамбля (подраздел 5.4.1)."""
    zs = logits(nets, In, dev)
    Ps = [torch.softmax(z, 1) for z in zs]
    Pbar = torch.stack(Ps).mean(0)
    x = torch.from_numpy(np.ascontiguousarray(np.moveaxis(In, 2, 0))).to(dev)
    A = Lr.heart_A(cfg["a_forb"], dev)
    op = Lr.Operator(x, Pbar, A, cfg["sigma_I_layer"], cfg["sigma_P_layer"], cfg["mu_U"])
    Ds = [Lr.cost(P) for P in Ps]
    ys, its = [], []
    for D in Ds:
        y, it, _ = Lr.solve(D, op, lam, cfg["T"], tol=cfg["tol"], maxit=cfg["maxit"])
        ys.append(y); its.append(it)
    ybar = torch.stack(ys).mean(0)
    Dbar = torch.stack(Ds).mean(0)
    LF_bound = lam * Lr.A_inf(A) / (2 * cfg["T"])
    LF_emp = float(lam * op.norm2().max() / (2 * cfg["T"]))
    lhs = float(np.mean([float(((y - ybar) ** 2).sum()) for y in ys]))
    rhs = float(np.mean([float(((D - Dbar) ** 2).sum()) for D in Ds])) / (4 * cfg["T"] ** 2 * (1 - LF_bound) ** 2)
    rhs_emp = rhs * (1 - LF_bound) ** 2 / (1 - LF_emp) ** 2
    to = lambda t: np.moveaxis(t.float().cpu().numpy(), 0, -1)       # (Z, K, H, W) -> (K, H, W, Z)
    res = {"Pbar": to(Pbar), "ybar": to(ybar), "it_mean": float(np.mean(its)), "it_max": int(max(its)),
           "LF_bound": LF_bound, "LF_emp": LF_emp, "lhs528": lhs, "rhs528": rhs, "rhs528_emp": rhs_emp}
    if want_members:
        res["P"] = np.stack([to(P) for P in Ps])
        res["ystar"] = np.stack([to(y) for y in ys])
    return res


def save_member(net, path):
    torch.save(net.state_dict(), path)


def load_member(path, base):
    n = UNet(base)
    n.load_state_dict(torch.load(path, map_location="cpu"))
    n.eval()
    return n
