"""Device-independent entropy parameters for the L2 coder (supervisor review v1.2, N6; started 5 Dec 2026).

Problem (evidence/cross_device.json): the float networks that give the entropy parameters differ slightly between GPU and CPU, one
flipped table index desynchronises the rANS decoder, and the receiver silently decodes garbage. float64 alone still fails
(evidence/cross_device_fp64.json).

Principle (as integer networks, Balle et al. 2019, done here by post-training conversion of the trained float model):
  * every value on the parameter path is an INTEGER held in a float64 tensor; IEEE float64 +, -, *, / and floor are exact or
    correctly rounded on every IEEE device, and a sum of integers is exact in any order while it stays below 2^53;
  * convolutions run in float64 with cuDNN disabled (direct / GEMM accumulation; FFT and Winograd algorithms are not exact), on
    integer inputs and integer weights, then requantised by a power of two with floor: bit-identical on CPU and GPU;
  * transcendental functions never run at coding time on data: log is frexp (exact) + a stored mantissa table, asinh is a stored
    table, and exp / sigmoid in the output are replaced by integer comparisons with stored thresholds;
  * all tables and thresholds are buffers of the converted model, so encoder and decoder use the same stored numbers.
Activations carry FA fractional bits. Leaky ReLU slope 0.01 becomes 41 / 4096.
The bound never depends on this: d is coded exactly whatever the parameters; only the bits and the decodability across devices do.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .l2 import ORDER, PHASES, SCALES
from .l2f import FRAC_BELOW, NF, NW, L2SpatialF

FA = 12                     # fractional bits of activations and features
ONE = float(2 ** FA)
W_MAX_BITS = 14             # |integer weight| < 2^14
LOG_MANT_BITS = 16          # mantissa table of det_log
ASINH_R = 4095              # asinh table covers |d| <= ASINH_R (larger residuals are clamped in the FEATURE only)
SLOPE_NUM, SLOPE_DEN = 41.0, 4096.0
EXACT = 2.0 ** 53


def _floor_div_pow2(x, bits):
    return torch.floor(x / float(2 ** bits))


class IConv(nn.Module):
    """Integer convolution: y = floor((conv(x, W_int) + b_int + 2^(fw-1)) / 2^fw), x and y at FA fractional bits."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        w = conv.weight.detach().double()
        fw = int(W_MAX_BITS - 1 - math.ceil(math.log2(float(w.abs().max()) + 1e-12)))
        self.fw, self.padding = fw, conv.padding
        self.register_buffer("W", torch.round(w * 2.0 ** fw))
        b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float64)
        self.register_buffer("b", torch.round(b * 2.0 ** fw * ONE))

    def forward(self, x):
        with torch.backends.cudnn.flags(enabled=False):
            acc = F.conv2d(x, self.W, self.b, padding=self.padding)
        return torch.floor((acc + 2.0 ** (self.fw - 1)) / 2.0 ** self.fw)


def ileaky(x):
    return torch.where(x >= 0, x, torch.floor(x * SLOPE_NUM / SLOPE_DEN))


class IHead(nn.Module):
    """Integer version of l2.Head's net: conv3x3, leaky, residual blocks (conv3x3, leaky, conv3x3, +x), conv1x1."""

    def __init__(self, head):
        super().__init__()
        net = head.net
        self.c0 = IConv(net[0]); self.blocks = nn.ModuleList()
        for blk in net[2:-1]:
            self.blocks.append(nn.ModuleList([IConv(blk.b[0]), IConv(blk.b[2])]))
        self.out = IConv(net[-1])
        self.max_abs = 0.0                                  # largest |activation| seen (overflow check, see check_range)

    def forward(self, f):
        h = ileaky(self.c0(f)); m = float(h.abs().max())
        for a, b in self.blocks:
            h = h + b(ileaky(a(h))); m = max(m, float(h.abs().max()))
        self.max_abs = max(self.max_abs, m)
        return self.out(h)


class IntL2F(nn.Module):
    """Integer conversion of a trained L2SpatialF (row H / I coder). Same passes, planes, tables and rANS coder."""

    def __init__(self, fl: L2SpatialF):
        super().__init__()
        self.heads = nn.ModuleList([IHead(h) for h in fl.heads])
        self.cond = fl.cond
        mant = 0.5 + (np.arange(2 ** LOG_MANT_BITS) + 0.5) / 2 ** (LOG_MANT_BITS + 1)            # mantissa cell centres in [0.5, 1)
        self.register_buffer("log_mant", torch.from_numpy(np.round(np.log(mant) * ONE)))
        self.register_buffer("ln2", torch.tensor(float(np.round(math.log(2.0) * ONE * 2 ** 8)), dtype=torch.float64))  # FA + 8 bits
        self.register_buffer("asinh_t", torch.from_numpy(np.round(np.arcsinh(np.arange(-ASINH_R, ASINH_R + 1)) * ONE)))
        self.register_buffer("t_scale", torch.from_numpy(np.log(np.array(SCALES)) * ONE))          # log scale thresholds
        self.register_buffer("t_w", torch.from_numpy(np.log(((np.arange(NW - 1) + 0.5) / (NW - 1)) /
                                                             (1 - (np.arange(NW - 1) + 0.5) / (NW - 1))) * ONE))
        self.register_buffer("small", torch.tensor(np.array(SCALES) < FRAC_BELOW))
        self.register_buffer("base", fl.cond.base.clone())

    # ---------------------------------------------------------------- deterministic inputs
    def det_log(self, x):
        """round(ln(x) * ONE) up to the table's resolution, x > 0 float64; frexp is exact, so this is device-independent."""
        m, e = torch.frexp(x)
        i = torch.floor((m - 0.5) * 2.0 ** (LOG_MANT_BITS + 1)).long().clamp(0, 2 ** LOG_MANT_BITS - 1)
        return self.log_mant[i] + torch.floor(e.double() * self.ln2 / 2.0 ** 8 + 0.5)

    def inputs(self, XH, black, white, noise, widths):
        """XH (1,4,H,W) integer DN as float64; widths (1,4,H,W) integer bin width at q(XH); noise: 4 dicts {a, b}.
        Returns xh (1,4,H,W) and aux (1,8,H,W) = [log width, log(sigma / width)], all integers at FA bits."""
        xh = torch.floor((XH - black) * ONE / (white - black))
        lw = self.det_log(widths)
        var = torch.stack([noise[p]["a"] * (XH[:, p] - black).clamp_min(0) + noise[p]["b"] for p in range(4)], 1)
        lsig = torch.floor(self.det_log(var) / 2) - lw
        return xh, torch.cat([lw, lsig], 1)

    def features(self, xh, aux, k, dk, known, step):
        B, _, H, W = xh.shape
        kk = torch.full((B, 1, H, W), float(round(k * ONE)), dtype=torch.float64, device=xh.device)
        ad = self.asinh_t[(dk.clamp(-ASINH_R, ASINH_R) + ASINH_R).long()]
        oh = torch.zeros(B, 4, H, W, dtype=torch.float64, device=xh.device); oh[:, step] = ONE
        return torch.cat([xh, aux, kk, ad, known * ONE, oh], 1)

    # ---------------------------------------------------------------- parameters -> table indexes, integers only
    def indexes(self, o, aux, p):
        mu, ls, wl = o[:, 0:1], o[:, 1:2], o[:, 2:3]
        z = ls + aux[:, 4 + p:5 + p]                                                 # log scale relative to ONE
        si = (z.unsqueeze(-1) > self.t_scale).sum(-1).clamp(0, len(SCALES) - 1)      # first SCALES[i] >= exp(z)
        small = self.small[si]
        m8 = torch.floor((mu * NF + ONE / 2) / ONE)                                  # mean in 1/NF units
        f = torch.remainder(m8, NF); n_small = torch.floor(m8 / NF); n_large = torch.floor((2 * m8 + NF) / (2 * NF))
        wi = (wl.unsqueeze(-1) > self.t_w).sum(-1)
        idx = self.base[si] + torch.where(small, f.long() * NW + wi, wi)
        return idx, torch.where(small, n_small, n_large).long()

    @staticmethod
    def sel(t, step):
        a, b = PHASES[step]
        return t[..., a::2, b::2]

    @torch.no_grad()
    def compress(self, xh, aux, k, d):
        known = torch.zeros_like(d); dk = torch.zeros_like(d); out = []
        for h, p in zip(self.heads, ORDER):
            for s in range(4):
                a, b = PHASES[s]; dv = d[:, p:p + 1, a::2, b::2]
                if dv.numel() == 0:
                    out.append(b""); continue
                idx, n = self.indexes(h(self.features(xh, aux, k, dk, known, s)), aux, p)
                out.append(self.cond.compress(dv, self.sel(idx, s), self.sel(n, s)))
                known[:, p, a::2, b::2] = 1; dk[:, p, a::2, b::2] = d[:, p, a::2, b::2]
        return out

    @torch.no_grad()
    def decompress(self, strings, xh, aux, k):
        known = torch.zeros_like(xh); dk = torch.zeros_like(xh); it = iter(strings)
        for h, p in zip(self.heads, ORDER):
            for s in range(4):
                a, b = PHASES[s]; st = next(it)
                if dk[:, p, a::2, b::2].numel() == 0:
                    continue
                idx, n = self.indexes(h(self.features(xh, aux, k, dk, known, s)), aux, p)
                known[:, p, a::2, b::2] = 1
                dk[:, p, a::2, b::2] = self.cond.decompress(st, self.sel(idx, s), self.sel(n, s)[:, 0]).double()
        return dk

    def check_range(self):
        """Largest |activation| seen times the largest |weight| times the fan-in must stay below 2^53 (exact sums)."""
        worst = 0.0
        for h in self.heads:
            for c in [h.c0, h.out] + [x for blk in h.blocks for x in blk]:
                fan = c.W.shape[1] * c.W.shape[2] * c.W.shape[3]
                worst = max(worst, (max(h.max_abs, 64 * ONE)) * float(c.W.abs().max()) * fan + float(c.b.abs().max()))
        return worst, worst < EXACT


def side_inputs(meta, k, P, XH):
    """Integer residual d, bin index q(XH) and integer bin width at q(XH), per plane, from the file's own quantiser tables
    (train_l2.bins_starts on the CPU in numpy: integer outputs). P, XH: (1,4,H,W) integer DN float64 on any device."""
    from .train_l2 import bins_starts
    d = torch.empty_like(XH); wd = torch.empty_like(XH); qh = torch.empty_like(XH, dtype=torch.long)
    for p in range(4):
        st, _ = bins_starts(k, meta["noise"][p]["a"], meta["noise"][p]["b"], meta["black"], int(meta["white"]))
        ends = np.append(st[1:], int(meta["white"]) + 1)
        st_t = torch.from_numpy(st).to(XH.device); w_t = torch.from_numpy((ends - st).astype(np.float64)).to(XH.device)
        q = torch.searchsorted(st_t, P[0, p].long().contiguous(), right=True) - 1
        qb = torch.searchsorted(st_t, XH[0, p].long().contiguous(), right=True) - 1
        d[0, p] = (q - qb).double(); wd[0, p] = w_t[qb]; qh[0, p] = qb
    return d, wd, qh


def convert(fl: L2SpatialF) -> IntL2F:
    m = IntL2F(fl.cpu()).double()
    m.cond = fl.cond
    return m
