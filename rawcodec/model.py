"""4-plane RAW codec (layer L1) on the author's ported CompressAI.

RawMSH: the port's MeanScaleHyperprior with a 4-plane (R, G1, G2, B, canonical RGGB) input and output; everything else (GDN
transforms, hyperprior, Gaussian conditional, rANS coder) is the port's, unchanged. Input and output are the companded planes in
[0, 1]. The analysis transform downsamples by 8 and the hyper-analysis by 4 more, so inputs are padded to a multiple of 32.

Compander (fixed, not learned in this first version): y = log(1 + mu x) / log(1 + mu), x = (DN - black) / (white - black);
mu = 0 is linear. Noise in companded units is propagated through the compander's slope.
"""
import math

import torch
import torch.nn.functional as F

from .port import priors
from models.AEs.utils import conv, deconv  # noqa: E402  (importable once port.py put omnidet on sys.path)

PAD = 32


class RawMSH(priors.MeanScaleHyperprior):
    def __init__(self, N=128, M=192, planes=4):
        super().__init__(N, M)
        self.g_a[0] = conv(planes, N, stride=1, kernel_size=3)
        self.g_s[-1] = deconv(N, planes)
        self.planes = planes


class Compander:
    def __init__(self, mu=0.0):
        self.mu = float(mu)

    def fwd(self, x):
        return x if self.mu == 0 else torch.log1p(self.mu * x) / math.log1p(self.mu)

    def inv(self, y):
        return y if self.mu == 0 else torch.expm1(y * math.log1p(self.mu)) / self.mu


def pad32(x):
    h, w = x.shape[-2:]
    ph, pw = (-h) % PAD, (-w) % PAD
    return F.pad(x, (0, pw, 0, ph), mode="replicate"), (h, w)


def bpp(likelihoods, n_sensor_px):
    """Bits per SENSOR pixel (each packed position holds 4 sensor pixels)."""
    return sum(-torch.log2(l.clamp_min(1e-9)).sum() for l in likelihoods.values()) / n_sensor_px
