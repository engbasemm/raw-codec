"""RAW-JointGAD core (PLAN 2a, agreed 4 Dec 2026), framework-free parts; the mmdet wrappers are in rawdet/models.py.

    4 Bayer planes x (canonical RGGB, linear, (DN - black) / (white - black))
      -> MuZone4 (paper 1's 7-scalar core on the 4 planes)
      -> ResNet stem (conv 7x7 s2, BN, ReLU, max-pool s2): F0, 64 channels at 1/4 of the packed grid = the L1 latent
      -> LatentCodec: y = F0 / step (learned per-channel step), hyperprior + checkerboard context, real rANS bitstreams
      -> synthesis g_s: y_hat * step -> x_hat (4 planes, linear) ; distortion in noise units, D = mean(((x_hat - x) / sigma(x))^2)
    and the detector's stages 1-4 read either
      path R (default since 4 Dec 2026, author decision): the decoded latent F0_hat = (round(y - mean) + mean) * step, i.e. what
        the receiver gets from the L1 bitstream (split inference). In training the rounding is a straight-through estimate, so
        the detection loss reaches the step, the stem and MuZone4 (not the entropy model, which only sets the rate). At
        inference F0_hat equals the bitstream decoder's y_hat * step (checked by tools/test_jointgad.py).
      path S: F0 itself, on board, before coding (no bits; the detector's accuracy does not depend on the rate).
The rate and distortion gradients reach the codec, the stem and MuZone4 only: stages 1-4 are not on the codec's path.

F0's grid must be divisible by 4 (hyper-analysis) and even (checkerboard squeeze): packed input divisible by 16.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ckbd import CheckerboardConv, anchor_mask, squeeze, unsqueeze, ste_round
from .port import entropy_models, layers
from models.AEs.utils import conv, deconv  # noqa: E402  (on sys.path through port.py)

ZONES = ((0.00, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.00))
GAIN_INIT = (1.5, 1.1, 1.1, 0.8)          # paper 1's starting values (screened on LOD fold 0)


class MuZone4(nn.Module):
    """Paper 1's core (mu-law, zone gains, contrast, smoothing; 7 scalars) on the 4 Bayer planes: the same scalars for every
    plane, the fixed 3x3 box filter applied per plane (on the half-resolution plane grid, i.e. 6x6 sensor pixels)."""

    def __init__(self, init_rho=1.3, init_gain=GAIN_INIT, init_beta=1.2, init_eta=0.3, tau=0.05):
        super().__init__()
        self.rho = nn.Parameter(torch.tensor([float(init_rho)]))
        self.gain = nn.Parameter(torch.tensor([float(g) for g in init_gain]))
        self.beta = nn.Parameter(torch.tensor([float(init_beta)]))
        self.eta = nn.Parameter(torch.tensor([float(init_eta)]))
        self.tau = tau
        self.register_buffer("box", torch.full((4, 1, 3, 3), 1.0 / 9.0))

    def forward(self, x):
        x = x.clamp(0, 1)
        mu = torch.exp(self.rho.clamp(-3.0, 6.0))
        x = torch.log1p(mu * x) / torch.log1p(mu)
        m = [torch.sigmoid((x - lo) / self.tau) * torch.sigmoid((hi - x) / self.tau) for lo, hi in ZONES]
        tot = sum(m) + 1e-7
        g = self.gain.clamp(0.5, 3.0)
        x = sum(x * g[i] * m[i] / tot for i in range(len(ZONES))).clamp(0, 1)
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = ((x - mean) * self.beta.clamp(0.8, 2.0) + mean).clamp(0, 1)
        lam = torch.sigmoid(self.eta).clamp(max=0.8)
        x = x + (F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), self.box, groups=4) - x) * lam
        return x.clamp(0, 1)


class LatentCodec(nn.Module):
    """Codes F0 (B, M, h, w). y = F0 / step; hyperprior (N channels, 4x down) + checkerboard context; Gaussian conditional."""

    def __init__(self, M=64, N=128, step_init=0.1, planes=4, synth=128):
        super().__init__()
        self.M = M
        self.log_step = nn.Parameter(torch.full((1, M, 1, 1), float(torch.log(torch.tensor(step_init)))))
        self.h_a = nn.Sequential(conv(M, N, stride=1, kernel_size=3), nn.LeakyReLU(inplace=True),
                                 conv(N, N), nn.LeakyReLU(inplace=True), conv(N, N))
        self.h_s = nn.Sequential(deconv(N, M), nn.LeakyReLU(inplace=True), deconv(M, M * 3 // 2), nn.LeakyReLU(inplace=True),
                                 conv(M * 3 // 2, 2 * M, stride=1, kernel_size=3))
        self.entropy_bottleneck = entropy_models.EntropyBottleneck(N)
        self.gaussian_conditional = entropy_models.GaussianConditional(None)
        self.context_prediction = CheckerboardConv(M, 2 * M)
        self.entropy_parameters = nn.Sequential(
            nn.Conv2d(4 * M, 10 * M // 3, 1), nn.LeakyReLU(inplace=True),
            nn.Conv2d(10 * M // 3, 8 * M // 3, 1), nn.LeakyReLU(inplace=True),
            nn.Conv2d(8 * M // 3, 2 * M, 1))
        # attention synthesis (Cheng et al. 2020 blocks of the port): stride-4 latent -> 4 planes at the packed grid
        self.g_s = nn.Sequential(layers.AttentionBlock(M), layers.ResidualBlockUpsample(M, synth, 2),
                                 layers.ResidualBlock(synth, synth), layers.ResidualBlockUpsample(synth, synth, 2),
                                 layers.AttentionBlock(synth), layers.conv3x3(synth, planes))

    def _params(self, hyper, ctx):
        return self.entropy_parameters(torch.cat([hyper, ctx], 1)).chunk(2, 1)

    def forward(self, f0, synth=True):
        step = torch.exp(self.log_step)
        y = f0 / step
        z = self.h_a(y)
        z_hat, z_lik = self.entropy_bottleneck(z)
        hyper = self.h_s(z_hat)
        am = anchor_mask(*y.shape[-2:], y.device)
        s_a, m_a = self._params(hyper, torch.zeros_like(hyper))
        y_anchor = (ste_round(y - m_a) + m_a) * am
        s_n, m_n = self._params(hyper, self.context_prediction(y_anchor))
        scales, means = torch.where(am, s_a, s_n), torch.where(am, m_a, m_n)
        _, y_lik = self.gaussian_conditional(y, scales, means=means)
        f0_hat = (ste_round(y - means) + means) * step          # = the decoder's y_hat * step at inference
        x_hat = self.g_s(f0_hat) if synth else None
        return {"x_hat": x_hat, "f0_hat": f0_hat, "likelihoods": {"y": y_lik, "z": z_lik}}

    @torch.no_grad()
    def compress(self, f0):
        y = f0 / torch.exp(self.log_step)
        z = self.h_a(y)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        hyper = self.h_s(z_hat); gc = self.gaussian_conditional
        s_a, m_a = self._params(hyper, torch.zeros_like(hyper))
        ya, yn = squeeze(y); sa, _ = squeeze(s_a); ma, _ = squeeze(m_a)
        ia = gc.build_indexes(sa)
        a_strings = gc.compress(ya, ia, means=ma)
        ya_hat = gc.decompress(a_strings, ia, means=ma)
        s_n, m_n = self._params(hyper, self.context_prediction(unsqueeze(ya_hat, torch.zeros_like(ya_hat))))
        _, sn = squeeze(s_n); _, mn = squeeze(m_n)
        n_strings = gc.compress(yn, gc.build_indexes(sn), means=mn)
        return {"strings": [a_strings, n_strings, z_strings], "shape": z.size()[-2:]}

    @torch.no_grad()
    def decompress(self, strings, shape):
        a_strings, n_strings, z_strings = strings
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape)
        hyper = self.h_s(z_hat); gc = self.gaussian_conditional
        s_a, m_a = self._params(hyper, torch.zeros_like(hyper))
        sa, _ = squeeze(s_a); ma, _ = squeeze(m_a)
        ya_hat = gc.decompress(a_strings, gc.build_indexes(sa), means=ma)
        s_n, m_n = self._params(hyper, self.context_prediction(unsqueeze(ya_hat, torch.zeros_like(ya_hat))))
        _, sn = squeeze(s_n); _, mn = squeeze(m_n)
        yn_hat = gc.decompress(n_strings, gc.build_indexes(sn), means=mn)
        y_hat = unsqueeze(ya_hat, yn_hat)
        return {"y_hat": y_hat, "x_hat": self.g_s(y_hat * torch.exp(self.log_step)).clamp(0, 1)}


def sigma_map(x, noise, black, white):
    """Noise std of each pixel of x (B, 4, H, W; normalised linear) in normalised units; noise: per image a list of 4 {a, b}
    (DN units, var = a (DN - black) + b), black / white: per image."""
    out = []
    for i in range(x.shape[0]):
        rng = float(white[i]) - float(black[i])
        a = torch.tensor([p["a"] for p in noise[i]], device=x.device, dtype=x.dtype).view(4, 1, 1)
        b = torch.tensor([p["b"] for p in noise[i]], device=x.device, dtype=x.dtype).view(4, 1, 1)
        out.append(torch.sqrt((a * x[i].clamp(min=0) * rng + b).clamp(min=1e-6)) / rng)
    return torch.stack(out)


def rate_bpp(likelihoods, n_sensor_px):
    return sum(-torch.log2(l.clamp_min(1e-9)).sum() for l in likelihoods.values()) / n_sensor_px
