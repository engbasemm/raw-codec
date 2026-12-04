"""L2SpatialF (4 Dec 2026, row H): the spatial L2 of l2.py with a better per-pixel distribution. Same passes, planes, inputs and
bound (the bound holds whatever the coder does: the decoder gets d exactly; the distribution only decides the bits).

Why (evidence in PLAN.md, 4 Dec): rows D/E lose to the floor at k = 1 (-9.4 %) where the noise limit allows +17 %. At k = 1 the
index residual d is mostly -1, 0, +1, and l2.py codes it with an INTEGER mean (the coder's tables are indexed by scale only), so a
predicted mean of 0.4 cannot be expressed. Three changes:
  1. fractional mean: mu on a 1/NF grid; tables indexed by (scale, fraction of the mean, mixture weight); the integer part of the
     mean is subtracted before coding. For scales >= FRAC_BELOW the fraction is dropped (cost < 0.01 bit).
  2. noise-matched family: w * Gaussian + (1 - w) * Laplacian, same variance s^2, w on NW levels (the residual is sensor noise,
     ~Gaussian, plus L1 prediction errors, heavy-tailed).
  3. the known noise as an input: lsig = log(sigma(x_l1) / bin width), the sensor noise in index units from the file's own fit,
     per plane; the head predicts the scale relative to it (s = exp(head + lsig)). At k = 0 l2.py had no access to the file's
     noise level at all (inputs were normalised).
Quantisation of mu and w is the same in training (straight-through) and coding; the scale uses the next table scale up when coding.
"""
import math

import numpy as np
import torch
import torch.nn as nn

from .l2 import ARCHS as _ARCHS, ORDER, PHASES, SCALES, Head, ste_round
from .port import entropy_models

NF, NW, FRAC_BELOW, TAIL = 8, 4, 4.0, 1e-3
SQ2 = math.sqrt(2.0)


def mix_cdf(z, s, w):
    """CDF at z of w N(0, s^2) + (1 - w) Laplace(0, s / sqrt 2). Works on tensors (torch) or float64 numpy arrays."""
    if isinstance(z, torch.Tensor):
        g = 0.5 * torch.erfc(-z / (s * SQ2))
        t = z * SQ2 / s
        lap = torch.where(t < 0, 0.5 * torch.exp(t.clamp(max=0)), 1 - 0.5 * torch.exp(-t.clamp(min=0)))
        return w * g + (1 - w) * lap
    from scipy.special import erfc
    g = 0.5 * erfc(-z / (s * SQ2)); t = z * SQ2 / s
    lap = np.where(t < 0, 0.5 * np.exp(np.minimum(t, 0)), 1 - 0.5 * np.exp(-np.maximum(t, 0)))
    return w * g + (1 - w) * lap


class MixConditional(nn.Module):
    """Tables over (scale, fraction, weight); ragged CDF lists for the port's rANS coder (encode/decode_with_indexes)."""

    def __init__(self):
        super().__init__()
        self.scales = torch.tensor(SCALES, dtype=torch.float64)
        self.small = self.scales < FRAC_BELOW
        per = torch.where(self.small, torch.tensor(NF * NW), torch.tensor(NW))
        self.base = torch.cumsum(per, 0) - per
        self.coder = entropy_models.EntropyModel().entropy_coder
        self.cdfs = None

    def update(self):
        cdfs, lens, offs = [], [], []
        for i, s in enumerate(SCALES):
            c = int(math.ceil(s / SQ2 * math.log(1 / TAIL))) + 1
            t = np.arange(-c, c + 1, dtype=np.float64)
            for f in (range(NF) if self.small[i] else [0]):
                for wi in range(NW):
                    w, fr = wi / (NW - 1), f / NF
                    pmf = mix_cdf(t + 0.5 - fr, s, w) - mix_cdf(t - 0.5 - fr, s, w)
                    tail = max(1.0 - pmf.sum(), 1e-9)
                    cdf = entropy_models.pmf_to_quantized_cdf(torch.tensor(np.append(pmf, tail), dtype=torch.float32), 16)
                    cdfs.append(cdf.tolist()); lens.append(len(t) + 2); offs.append(-c)
        self.cdfs, self.lens, self.offs = cdfs, lens, offs
        assert len(cdfs) == int(self.base[-1] + (NF * NW if self.small[-1] else NW))

    @staticmethod
    def quantise(mu, wl):
        """Training and coding: mean on a 1/NF grid, weight on NW levels (straight-through)."""
        mu_q = ste_round(mu * NF) / NF
        w_q = ste_round(torch.sigmoid(wl) * (NW - 1)) / (NW - 1)
        return mu_q, w_q

    @staticmethod
    def likelihood(d, mu_q, s, w_q):
        return (mix_cdf(d - mu_q + 0.5, s, w_q) - mix_cdf(d - mu_q - 0.5, s, w_q)).clamp_min(1e-9)

    def indexes(self, mu_q, s, w_q):
        """-> (table index, integer base of the mean), both int64, same shape."""
        sc = self.scales.to(s.device)
        si = torch.searchsorted(sc, s.double().contiguous()).clamp(max=len(SCALES) - 1)
        small = self.small.to(s.device)[si]
        m8 = torch.round(mu_q.double() * NF).long()                  # mean in 1/NF units (exact: mu_q is on the grid)
        n_small, f = torch.div(m8, NF, rounding_mode="floor"), torch.remainder(m8, NF)
        n_large = torch.round(mu_q.double()).long()
        wi = torch.round(w_q.double() * (NW - 1)).long()
        idx = self.base.to(s.device)[si] + torch.where(small, f * NW + wi, wi)
        return idx, torch.where(small, n_small, n_large)

    def compress(self, d, idx, n):
        if self.cdfs is None:
            self.update()
        sym = (d.long() - n).reshape(-1).tolist()
        return self.coder.encode_with_indexes(sym, idx.reshape(-1).tolist(), self.cdfs, self.lens, self.offs)

    def decompress(self, string, idx, n):
        if self.cdfs is None:
            self.update()
        v = self.coder.decode_with_indexes(string, idx.reshape(-1).tolist(), self.cdfs, self.lens, self.offs)
        return torch.tensor(v, dtype=torch.long, device=n.device).reshape(n.shape) + n


class L2SpatialF(nn.Module):
    """Inputs per pixel: xh_n 4, logw 4, lsig 4, k 1, asinh(decoded d) 4, known mask 4, pass one-hot 4 = 25. The caller passes
    torch.cat([logw, lsig], 1) in the logw slot (needs_sigma = True)."""
    needs_sigma = True

    def __init__(self, c=64, blocks=3):
        super().__init__()
        self.heads = nn.ModuleList([Head(25, c, blocks) for _ in ORDER])
        for h in self.heads:                                         # third output: the mixture weight's logit
            last = h.net[-1]; h.net[-1] = nn.Conv2d(last.in_channels, 3, 1)
        self.cond = MixConditional()

    @staticmethod
    def features(xh_n, aux, k, dk, known, step):
        B, _, H, W = xh_n.shape
        kk = k.view(B, 1, 1, 1).expand(B, 1, H, W)
        oh = torch.zeros(B, 4, H, W, device=xh_n.device); oh[:, step] = 1
        return torch.cat([xh_n, aux, kk, torch.asinh(dk), known, oh], 1)

    @staticmethod
    def sel(t, step):
        a, b = PHASES[step]
        return t[..., a::2, b::2]

    def params(self, h, p, f, aux):
        mu, log_s, wl = h.net(f).chunk(3, 1)
        lsig = aux[:, 4 + p:5 + p]
        s = torch.exp((log_s + lsig).clamp(math.log(SCALES[0]), math.log(SCALES[-1])))   # clamp BEFORE exp (see l2.Head)
        mu_q, w_q = self.cond.quantise(mu, wl)
        return mu_q, s, w_q

    def forward(self, xh_n, aux, k, d, sample=True):
        B = d.shape[0]
        known = torch.zeros_like(d); bits = []
        for h, p in zip(self.heads, ORDER):
            steps = [int(torch.randint(4, (1,)))] if sample else range(4)
            tot = 0
            for s in steps:
                kn = known.clone()
                for s2 in range(s):
                    a, b = PHASES[s2]; kn[:, p, a::2, b::2] = 1
                mu_q, sc, w_q = self.params(h, p, self.features(xh_n, aux, k, d * kn, kn, s), aux)
                lik = self.cond.likelihood(self.sel(d[:, p:p + 1], s), self.sel(mu_q, s), self.sel(sc, s), self.sel(w_q, s))
                tot = tot + -torch.log2(lik).flatten(1).sum(1)
            bits.append(tot * (4 if sample else 1))
            known = known.clone(); known[:, p] = 1
        return torch.stack(bits, 1)

    @torch.no_grad()
    def compress(self, xh_n, aux, k, d):
        known = torch.zeros_like(d); dk = torch.zeros_like(d); out = []
        for h, p in zip(self.heads, ORDER):
            for s in range(4):
                a, b = PHASES[s]
                dv = d[:, p:p + 1, a::2, b::2]
                if dv.numel() == 0:
                    out.append(b""); continue
                mu_q, sc, w_q = self.params(h, p, self.features(xh_n, aux, k, dk, known, s), aux)
                idx, n = self.cond.indexes(self.sel(mu_q, s), self.sel(sc, s), self.sel(w_q, s))
                out.append(self.cond.compress(dv, idx, n))
                known[:, p, a::2, b::2] = 1; dk[:, p, a::2, b::2] = d[:, p, a::2, b::2]
        return out

    @torch.no_grad()
    def decompress(self, strings, xh_n, aux, k):
        known = torch.zeros_like(xh_n); dk = torch.zeros_like(xh_n); it = iter(strings)
        for h, p in zip(self.heads, ORDER):
            for s in range(4):
                a, b = PHASES[s]; st = next(it)
                if dk[:, p, a::2, b::2].numel() == 0:
                    continue
                mu_q, sc, w_q = self.params(h, p, self.features(xh_n, aux, k, dk, known, s), aux)
                idx, n = self.cond.indexes(self.sel(mu_q, s), self.sel(sc, s), self.sel(w_q, s))
                known[:, p, a::2, b::2] = 1; dk[:, p, a::2, b::2] = self.cond.decompress(st, idx, n[:, 0]).float()
        return dk


def sigma_feature(tables, XH, fids, logw):
    """log(sigma(x_l1) / bin width) per plane: the sensor noise in index units at the L1 value (file's own fit)."""
    out = torch.empty_like(logw)
    for b in range(XH.shape[0]):
        m = tables.metas[int(fids[b])]
        for p in range(4):
            a_, b_ = m["noise"][p]["a"], m["noise"][p]["b"]
            out[b, p] = 0.5 * torch.log(a_ * (XH[b, p] - m["black"]).clamp_min(0) + b_) - logw[b, p]
    return out


ARCHS = dict(_ARCHS, spatialf=L2SpatialF)
