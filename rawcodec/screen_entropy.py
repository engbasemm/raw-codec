"""Entropy-model screening for the task layer (4 Dec 2026, author request: autoregressive (Balle/Minnen), JointGAD, self-attention).

Protocol (development, val split only). The trained JointGAD codec's front (MuZone4 + ResNet stem + learned step, runs/jgcodec_*) is
FROZEN and the latent is rounded to integers, yq = round(F0 / step). Every variant codes exactly the same symbols, so the decoded
F0_hat, the reconstruction and (under path R) the detector's input are identical: only the bits differ. Each variant trains its own
hyperprior + context + parameter network from scratch (same seed, data, steps, schedule) on rate alone. Rates are ESTIMATES
(-log2 likelihood; y + z, per sensor pixel); for ranking only, real bitstreams come later for the chosen model.

Variants
  hyper        mean-scale hyperprior, no context (Balle 2018 / Minnen 2018 without context)
  ckbd         + checkerboard spatial context, 2 parallel passes (He 2021; the current JointGAD codec)
  ar           + serial autoregressive context, masked 5x5 (Minnen 2018); h*w sequential decoding steps
  charm        + channel groups (8, 8, 16, 32) with checkerboard inside each group (ELIC-style, He 2022); 8 passes
  charm_attn   charm + windowed self-attention (8x8 windows, 4 heads) in each group's parameter network (Swin/TCM-style);
               causal by construction: in each pass it only mixes features that are already decoded
Output: <out>/screen.json (val bpp per variant over steps, parameters, sequential steps per 24 MP frame, GPU ms per 224 crop).

    python -m rawcodec.screen_entropy --l1 runs/jgcodec_l0.05_s0/last.pth --data <packed> --variant ckbd --out runs/screen_ckbd
"""
import argparse, json, math, os, random, time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .ckbd import CheckerboardConv, anchor_mask
from .data import PackedRaw
from .l1_any import load_l1
from .port import entropy_models, layers
from models.AEs.utils import conv, deconv  # noqa: E402  (on sys.path through port.py)

GROUPS = (8, 8, 16, 32)
VARIANTS = ("hyper", "ckbd", "ar", "charm", "charm_attn")


def param_net(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cin * 2 // 3, 1), nn.LeakyReLU(inplace=True),
                         nn.Conv2d(cin * 2 // 3, cin // 2, 1), nn.LeakyReLU(inplace=True), nn.Conv2d(cin // 2, cout, 1))


class WinAttn(nn.Module):
    """Pre-norm window self-attention + MLP on (B, D, H, W); H, W multiples of win."""

    def __init__(self, d, heads=4, win=8):
        super().__init__()
        self.win = win; self.n1 = nn.LayerNorm(d); self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d); self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        B, D, H, W = x.shape; w = self.win
        t = x.view(B, D, H // w, w, W // w, w).permute(0, 2, 4, 3, 5, 1).reshape(-1, w * w, D)
        h = self.n1(t); t = t + self.att(h, h, h, need_weights=False)[0]; t = t + self.mlp(self.n2(t))
        return t.view(B, H // w, W // w, w, w, D).permute(0, 5, 1, 3, 2, 4).reshape(B, D, H, W)


class AttnParams(nn.Module):
    def __init__(self, cin, cout, d=128):
        super().__init__()
        self.inp = nn.Conv2d(cin, d, 1); self.blocks = nn.Sequential(WinAttn(d), WinAttn(d)); self.out = param_net(d, cout)

    def forward(self, f):
        return self.out(self.blocks(self.inp(f)))


class EntropyModel(nn.Module):
    def __init__(self, variant, M=64, N=128):
        super().__init__()
        self.v, self.M = variant, M
        self.h_a = nn.Sequential(conv(M, N, stride=1, kernel_size=3), nn.LeakyReLU(inplace=True),
                                 conv(N, N), nn.LeakyReLU(inplace=True), conv(N, N))
        self.h_s = nn.Sequential(deconv(N, M), nn.LeakyReLU(inplace=True), deconv(M, M * 3 // 2), nn.LeakyReLU(inplace=True),
                                 conv(M * 3 // 2, 2 * M, stride=1, kernel_size=3))
        self.eb = entropy_models.EntropyBottleneck(N)
        self.gc = entropy_models.GaussianConditional(None)
        if variant == "hyper":
            self.ep = param_net(2 * M, 2 * M)
        elif variant == "ckbd":
            self.sp = CheckerboardConv(M, 2 * M); self.ep = param_net(4 * M, 2 * M)
        elif variant == "ar":
            self.sp = layers.MaskedConv2d(M, 2 * M, 5, padding=2, mask_type="A"); self.ep = param_net(4 * M, 2 * M)
        else:
            P = AttnParams if variant == "charm_attn" else param_net
            self.sp = nn.ModuleList([CheckerboardConv(c, 2 * c) for c in GROUPS])
            self.ch = nn.ModuleList([None] + [nn.Sequential(nn.Conv2d(sum(GROUPS[:g]), 64, 5, padding=2), nn.LeakyReLU(inplace=True),
                                                            nn.Conv2d(64, 64, 5, padding=2), nn.LeakyReLU(inplace=True),
                                                            nn.Conv2d(64, 2 * M, 5, padding=2)) for g in range(1, len(GROUPS))])
            self.ep = nn.ModuleList([P(2 * M + (2 * M if g else 0) + 2 * c, 2 * c) for g, c in enumerate(GROUPS)])

    def lik(self, yq, s, m):
        return self.gc._likelihood(yq, s.clamp_min(0.11), m).clamp_min(1e-9)

    def forward(self, yq, zsrc=None):
        z = self.h_a(yq if zsrc is None else zsrc)            # zsrc: tests only (hold the side information fixed)
        z_hat, z_lik = self.eb(z)
        hyper = self.h_s(z_hat)
        am = anchor_mask(*yq.shape[-2:], yq.device)
        if self.v == "hyper":
            s, m = self.ep(hyper).chunk(2, 1); return self.lik(yq, s, m), z_lik
        if self.v == "ar":
            s, m = self.ep(torch.cat([hyper, self.sp(yq)], 1)).chunk(2, 1); return self.lik(yq, s, m), z_lik
        if self.v == "ckbd":
            sa, ma = self.ep(torch.cat([hyper, torch.zeros_like(hyper)], 1)).chunk(2, 1)
            sn, mn = self.ep(torch.cat([hyper, self.sp(yq * am)], 1)).chunk(2, 1)
            return self.lik(yq, torch.where(am, sa, sn), torch.where(am, ma, mn)), z_lik
        liks, c0 = [], 0
        for g, c in enumerate(GROUPS):
            yg = yq[:, c0:c0 + c]
            base = [hyper] + ([self.ch[g](yq[:, :c0])] if g else [])
            sa, ma = self.ep[g](torch.cat(base + [torch.zeros(yg.shape[0], 2 * c, *yg.shape[-2:], device=yq.device)], 1)).chunk(2, 1)
            sn, mn = self.ep[g](torch.cat(base + [self.sp[g](yg * am)], 1)).chunk(2, 1)
            liks.append(self.lik(yg, torch.where(am, sa, sn), torch.where(am, ma, mn))); c0 += c
        return torch.cat(liks, 1), z_lik


def seq_steps(v, h=750, w=500):
    """Sequential entropy-decoding passes for a 24 MP frame (packed 3000 x 2000 -> latent 750 x 500)."""
    return {"hyper": 2, "ckbd": 3, "ar": 1 + h * w, "charm": 1 + 2 * len(GROUPS), "charm_attn": 1 + 2 * len(GROUPS)}[v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--variant", required=True, choices=VARIANTS); ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--crop", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--val-batches", type=int, default=0)   # smoke tests
    g = ap.parse_args()
    os.makedirs(g.out, exist_ok=True); json.dump(vars(g), open(os.path.join(g.out, "args.json"), "w"), indent=1)
    random.seed(g.seed); np.random.seed(g.seed); torch.manual_seed(g.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    front = load_l1(g.l1, dev)[0]                              # frozen, eval mode

    @torch.no_grad()
    def symbols(x):
        return torch.round(front.f0(x) / torch.exp(front.codec.log_step))

    em = EntropyModel(g.variant).to(dev)
    tr = PackedRaw(g.data, "train", crop=g.crop, augment=True); va = PackedRaw(g.data, "val", crop=g.crop, augment=False)
    gen = torch.Generator(); gen.manual_seed(g.seed)
    tl = DataLoader(tr, batch_size=g.batch, shuffle=True, num_workers=2, drop_last=True, generator=gen, persistent_workers=True)
    np.random.seed(1234); torch.manual_seed(1234)
    vfixed = [b for b in DataLoader(va, batch_size=g.batch, shuffle=False, num_workers=0)]
    vfixed = vfixed[: g.val_batches or None]
    np.random.seed(g.seed); torch.manual_seed(g.seed)
    main_p = [p for n, p in em.named_parameters() if not n.endswith(".quantiles")]
    aux_p = [p for n, p in em.named_parameters() if n.endswith(".quantiles")]
    opt = torch.optim.Adam(main_p, lr=g.lr); aux_opt = torch.optim.Adam(aux_p, lr=1e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(g.iters * 0.8), int(g.iters * 0.95)], 0.1)

    def bpp(t, n):
        return -torch.log2(t).sum() / n

    @torch.no_grad()
    def val():
        em.eval(); Y = Z = n = 0
        for x, _ in vfixed:
            x = x.to(dev); yl, zl = em(symbols(x)); Y += bpp(yl, 1).item(); Z += bpp(zl, 1).item(); n += x.numel()
        em.train()
        return dict(val_bpp=(Y + Z) / n, val_bpp_y=Y / n, val_bpp_z=Z / n)

    logf = open(os.path.join(g.out, "log.jsonl"), "a"); it, t0, hist = 0, time.time(), []
    nparam = sum(p.numel() for p in main_p)
    print(f"variant {g.variant}, {nparam} parameters, train crops {len(tr)}, val crops {len(va)}, device {dev}", flush=True)
    while it < g.iters:
        for x, _ in tl:
            x = x.to(dev, non_blocking=True); yq = symbols(x)
            yl, zl = em(yq); loss = (bpp(yl, 1) + bpp(zl, 1)) / x.numel()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(main_p, 1.0); opt.step(); sched.step()
            al = em.eb.loss(); aux_opt.zero_grad(); al.backward(); aux_opt.step()
            it += 1
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at step {it}")
            if it % 100 == 0:
                rec = dict(it=it, bpp=loss.item(), sec=round(time.time() - t0)); logf.write(json.dumps(rec) + "\n"); logf.flush()
            if it % g.val_every == 0 or it == g.iters:
                v = val(); v.update(it=it); hist.append(v); logf.write(json.dumps(v) + "\n"); logf.flush(); print(v, flush=True)
            if it >= g.iters:
                break
    em.eval()
    x = vfixed[0][0][:1].to(dev); yq = symbols(x)
    with torch.no_grad():
        for _ in range(3):
            em(yq)
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(20):
            em(yq)
        if dev == "cuda":
            torch.cuda.synchronize()
    ms = (time.time() - t1) / 20 * 1000
    out = dict(variant=g.variant, params=nparam, seq_steps_24mp=seq_steps(g.variant), ms_per_crop_parallel_estimate=ms,
               final=hist[-1], history=hist, l1=g.l1, note="estimated rates on identical integer symbols; ranking only")
    json.dump(out, open(os.path.join(g.out, "screen.json"), "w"), indent=1)
    open(os.path.join(g.out, "DONE"), "w").write(json.dumps(dict(it=it)))
    print(json.dumps({k: v for k, v in out.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
