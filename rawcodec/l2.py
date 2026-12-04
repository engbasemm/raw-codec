"""Learned L2 layer: codes the index residual d = q(x) - q(x_l1) of the noise-shaped quantiser (bounds.py), plane by plane in
CFA order G1 -> G2 -> R -> B, each plane's distribution predicted from what the decoder already has:
  the decoded L1 RAW (4 planes, normalised), the log bin width of q at x_l1 (how coarse the bound is there), k, and the
  residuals of the planes decoded before it (asinh-scaled) with a mask of which planes are known.
Per pixel: a discretised Laplacian with mean mu (rounded, so the integer residual is coded exactly) and scale s, coded with the
port's rANS coder through a Laplacian subclass of its GaussianConditional. The bound holds whatever the coder does (the decoder
gets d exactly); the coder only decides the bits.
"""
import math

import numpy as np
import scipy.stats
import torch
import torch.nn as nn

from .port import entropy_models

ORDER = [1, 2, 0, 3]          # G1, G2, R, B (canonical RGGB plane indices)
SCALES = np.exp(np.linspace(math.log(0.11), math.log(2000.0), 128)).tolist()


class LaplaceConditional(entropy_models.GaussianConditional):
    """Discretised Laplacian (scale b) in place of the Gaussian; tables and likelihood use the same two methods."""

    def __init__(self):
        super().__init__(SCALES, tail_mass=1e-3)     # 1e-3: keeps the largest table below rANS's 16-bit limit; rarer values bypass

    def _standardized_cumulative(self, t):
        return torch.where(t < 0, 0.5 * torch.exp(t.clamp(max=0)), 1 - 0.5 * torch.exp(-t.clamp(min=0)))

    @staticmethod
    def _standardized_quantile(q):
        return scipy.stats.laplace.ppf(q)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.LeakyReLU(inplace=True), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.b(x)


class Head(nn.Module):
    def __init__(self, cin=17, c=64, blocks=3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, c, 3, padding=1), nn.LeakyReLU(inplace=True),
                                 *[ResBlock(c) for _ in range(blocks)], nn.Conv2d(c, 2, 1))

    def forward(self, f):
        mu, log_s = self.net(f).chunk(2, 1)
        # clamp BEFORE exp (4 Dec): exp(large) = inf, and the clamp's zero gradient times inf gave NaN (run l2sp_nol1_s0, step 8200)
        return mu, torch.exp(log_s.clamp(math.log(0.11), math.log(2000.0)))


def ste_round(x):
    return (torch.round(x) - x).detach() + x


class L2Coder(nn.Module):
    def __init__(self, c=64, blocks=3):
        super().__init__()
        self.heads = nn.ModuleList([Head(17, c, blocks) for _ in ORDER])
        self.cond = LaplaceConditional()

    @staticmethod
    def features(xh_n, logw, k, d_known, known):
        """xh_n, logw: (B,4,H,W); k: (B,) ; d_known: (B,4,H,W) residuals of decoded planes (0 elsewhere); known: (B,4,1,1)."""
        B, _, H, W = xh_n.shape
        kk = k.view(B, 1, 1, 1).expand(B, 1, H, W)
        return torch.cat([xh_n, logw, kk, torch.asinh(d_known), known.expand(B, 4, H, W)], 1)

    def forward(self, xh_n, logw, k, d):
        """Training / estimate: d (B,4,H,W) integer residuals. Returns bits per plane, summed over pixels, (B, 4)."""
        B = d.shape[0]
        known = torch.zeros(B, 4, 1, 1, device=d.device); dk = torch.zeros_like(d)
        bits = []
        for h, p in zip(self.heads, ORDER):
            mu, s = h(self.features(xh_n, logw, k, dk, known))
            lik = self.cond._likelihood(d[:, p:p + 1], s, ste_round(mu)).clamp_min(1e-9)
            bits.append(-torch.log2(lik).flatten(1).sum(1))
            known = known.clone(); known[:, p] = 1
            dk = dk.clone(); dk[:, p] = d[:, p]
        return torch.stack(bits, 1)

    @torch.no_grad()
    def compress(self, xh_n, logw, k, d):
        """Batch of 1. Returns 4 strings (in ORDER). Teacher forcing equals decoding: the decoder knows each plane's d exactly."""
        known = torch.zeros(1, 4, 1, 1, device=d.device); dk = torch.zeros_like(d); out = []
        for h, p in zip(self.heads, ORDER):
            mu, s = h(self.features(xh_n, logw, k, dk, known))
            out.append(self.cond.compress(d[:, p:p + 1].float(), self.cond.build_indexes(s), means=torch.round(mu))[0])
            known[:, p] = 1; dk[:, p] = d[:, p]
        return out

    @torch.no_grad()
    def decompress(self, strings, xh_n, logw, k):
        known = torch.zeros(1, 4, 1, 1, device=xh_n.device); dk = torch.zeros_like(xh_n)
        for h, p, s_ in zip(self.heads, ORDER, strings):
            mu, s = h(self.features(xh_n, logw, k, dk, known))
            dp = self.cond.decompress([s_], self.cond.build_indexes(s), means=torch.round(mu))
            known[:, p] = 1; dk[:, p] = torch.round(dp[:, 0])
        return dk


# ---------------------------------------------------------------------------------------------------------------------------
# 4 Dec: L2Spatial. The first L2 (L2Coder) saw no decoded neighbours in its own plane and lost to JPEG XL at every k. Each plane is
# now coded in 4 passes over its 2x2 phases, PHASES[0..3] = (0,0), (1,1), (0,1), (1,0) (like a two-level checkerboard): pass 0 sees
# L1 + earlier planes only; pass 1 also its diagonal neighbours; passes 2 and 3 their 4-neighbours. One head per plane, shared
# over the passes, told the pass by a one-hot. Inputs: xh_n 4, logw 4, k 1, asinh(decoded d) 4, per-pixel known mask 4, pass 4 = 21.
# Training samples one pass per plane per batch and weights its bits by 4 (unbiased estimate, same cost as L2Coder).
PHASES = [(0, 0), (1, 1), (0, 1), (1, 0)]


class L2Spatial(nn.Module):
    def __init__(self, c=64, blocks=3):
        super().__init__()
        self.heads = nn.ModuleList([Head(21, c, blocks) for _ in ORDER])
        self.cond = LaplaceConditional()

    @staticmethod
    def features(xh_n, logw, k, dk, known, step):
        B, _, H, W = xh_n.shape
        kk = k.view(B, 1, 1, 1).expand(B, 1, H, W)
        oh = torch.zeros(B, 4, H, W, device=xh_n.device); oh[:, step] = 1
        return torch.cat([xh_n, logw, kk, torch.asinh(dk), known, oh], 1)

    @staticmethod
    def sel(t, step):
        a, b = PHASES[step]
        return t[..., a::2, b::2]

    def forward(self, xh_n, logw, k, d, sample=True):
        """d (B,4,H,W). Returns estimated bits per plane (B,4). sample=True: one random pass per plane, x4 (training)."""
        B = d.shape[0]
        known = torch.zeros_like(d); bits = []
        for h, p in zip(self.heads, ORDER):
            steps = [int(torch.randint(4, (1,)))] if sample else range(4)
            tot = 0
            for s in steps:
                kn = known.clone()
                for s2 in range(s):
                    a, b = PHASES[s2]; kn[:, p, a::2, b::2] = 1
                mu, sc = h(self.features(xh_n, logw, k, d * kn, kn, s))
                lik = self.cond._likelihood(self.sel(d[:, p:p + 1], s), self.sel(sc, s), ste_round(self.sel(mu, s))).clamp_min(1e-9)
                tot = tot + -torch.log2(lik).flatten(1).sum(1)
            bits.append(tot * (4 if sample else 1))
            known = known.clone(); known[:, p] = 1
        return torch.stack(bits, 1)

    @torch.no_grad()
    def compress(self, xh_n, logw, k, d):
        """Batch of 1. Returns 16 strings (planes in ORDER, passes 0..3)."""
        known = torch.zeros_like(d); dk = torch.zeros_like(d); out = []
        for h, p in zip(self.heads, ORDER):
            for s in range(4):
                a, b = PHASES[s]
                dv = d[:, p:p + 1, a::2, b::2].float().contiguous()
                if dv.numel() == 0:
                    out.append(b""); continue
                mu, sc = h(self.features(xh_n, logw, k, dk, known, s))
                out.append(self.cond.compress(dv, self.cond.build_indexes(self.sel(sc, s).contiguous()),
                                              means=torch.round(self.sel(mu, s)).contiguous())[0])
                known[:, p, a::2, b::2] = 1; dk[:, p, a::2, b::2] = d[:, p, a::2, b::2]
        return out

    @torch.no_grad()
    def decompress(self, strings, xh_n, logw, k):
        known = torch.zeros_like(xh_n); dk = torch.zeros_like(xh_n); it = iter(strings)
        for h, p in zip(self.heads, ORDER):
            for s in range(4):
                a, b = PHASES[s]; st = next(it)
                if dk[:, p, a::2, b::2].numel() == 0:
                    continue
                mu, sc = h(self.features(xh_n, logw, k, dk, known, s))
                dp = self.cond.decompress([st], self.cond.build_indexes(self.sel(sc, s).contiguous()),
                                          means=torch.round(self.sel(mu, s)).contiguous())
                known[:, p, a::2, b::2] = 1; dk[:, p, a::2, b::2] = torch.round(dp[:, 0])
        return dk


ARCHS = {"plane": L2Coder, "spatial": L2Spatial}
