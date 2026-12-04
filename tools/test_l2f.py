"""Checks of rawcodec/l2f.py (row H) on CPU; no data needed.
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 10 ~/miniconda3/envs/openmmlab/bin/python tools/test_l2f.py
"""
import math, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rawcodec.l2 import L2Spatial  # noqa: E402
from rawcodec.l2f import NF, NW, L2SpatialF, MixConditional, mix_cdf  # noqa: E402

ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c
res = []
torch.manual_seed(0); np.random.seed(0)

# 1. the two CDF implementations agree; pmfs sum to 1 minus a small tail
z = np.linspace(-20, 20, 401)
for s, w in ((0.3, 0.0), (1.0, 1 / 3), (5.0, 1.0)):
    a = mix_cdf(z, s, w); b = mix_cdf(torch.tensor(z), torch.tensor(s, dtype=torch.float64), torch.tensor(w, dtype=torch.float64)).numpy()
    res.append(ok(np.abs(a - b).max() < 1e-12 and np.all(np.diff(a) >= 0), f"mix_cdf numpy = torch, monotone (s {s}, w {w:.2f})"))

# 2. tables
c = MixConditional(); c.update()
res.append(ok(len(c.cdfs) == len(c.lens) == len(c.offs) and max(c.lens) < 65536, f"{len(c.cdfs)} tables, longest {max(c.lens)}"))

# 3. index arithmetic: integer base + fraction reproduce the quantised mean
mu = torch.tensor([-1.375, -0.125, 0.0, 0.375, 0.875, 2.5, 7.125]); s = torch.full_like(mu, 0.5); w = torch.full_like(mu, 1.0)
idx, n = c.indexes(mu, s, w)
f = (idx - c.base[torch.searchsorted(c.scales, s.double())]) // NW
res.append(ok(torch.allclose(n.double() + f.double() / NF, mu.double()), f"mean = base + fraction: {n.tolist()} + {(f / NF).tolist()}"))

# 4. full round trip through rANS with an untrained model, inputs of the real shapes; estimate vs real bits
m = L2SpatialF(32, 1).eval()
B, H, W = 1, 64, 96
xh = torch.rand(B, 4, H, W); logw = torch.zeros(B, 4, H, W); lsig = torch.full((B, 4, H, W), math.log(2.0))
aux = torch.cat([logw, lsig], 1); k = torch.tensor([0.0])
d = torch.round(torch.randn(B, 4, H, W) * 2 + 0.3)
d[0, 0, :4, :4] = 200                                                     # far-tail values (bypass path)
strings = m.compress(xh, aux, k, d)
dec = m.decompress(strings, xh, aux, k)
real = 8 * sum(len(x) for x in strings) / d.numel()
est = (m(xh, aux, k, d, sample=False).sum() / d.numel()).item()
res.append(ok(torch.equal(dec, d), f"round trip exact ({len(strings)} strings, incl. far-tail values)"))
res.append(ok(abs(real - est) / est < 0.08, f"real {real:.3f} vs estimated {est:.3f} bits per value"))

# 5. what the fractional mean is for: d ~ discretised noise with mean 0.4, s 0.45 (the k = 1 regime). Ideal code length with
#    the true fractional parameters (l2f) vs the best integer-mean Laplacian (l2.py's family), both on the real coder.
n = 200000
x = np.random.randn(n) * 0.45 + 0.4; d1 = torch.tensor(np.round(x), dtype=torch.float32).view(1, 1, 400, 500)
mu_q = torch.full_like(d1, 0.375); w_q = torch.ones_like(d1)
bits_f = [-torch.log2(c.likelihood(d1, mu_q, torch.full_like(d1, s_), w_q)).mean().item() for s_ in (0.35, 0.45, 0.55)]
lp = L2Spatial(8, 1).cond
best_int = min(-torch.log2(lp._likelihood(d1, torch.full_like(d1, b), torch.full_like(d1, m0)).clamp_min(1e-9)).mean().item()
               for b in np.exp(np.linspace(np.log(0.11), np.log(3), 40)) for m0 in (0.0, 1.0))
p = np.bincount(np.round(x).astype(int) + 5) / n; H0 = -(p[p > 0] * np.log2(p[p > 0])).sum()
res.append(ok(min(bits_f) < best_int, f"k = 1 regime: entropy {H0:.3f}, fractional-mean mixture {min(bits_f):.3f}, best "
              f"integer-mean Laplacian {best_int:.3f} bits/value ({100 * (1 - min(bits_f) / best_int):.0f} % less)"))
print("ALL PASS" if all(res) else "SOME FAILED")
