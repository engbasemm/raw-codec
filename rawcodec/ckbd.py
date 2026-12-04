"""Checkerboard context model (He et al., CVPR 2021) for the 4-plane RAW codec, on the author's CompressAI port.

Latent positions are split into anchors ((i + j) even) and non-anchors ((i + j) odd).
  pass 1: anchors are coded with the hyperprior alone (context input = 0);
  pass 2: a 5x5 convolution masked to the anchor positions of the neighbourhood reads the DECODED anchors and gives the context
          for the non-anchors.
Both passes are parallel (no position-by-position decoding). Anchors and non-anchors are squeezed into (B, M, H, W/2) tensors and
coded as two rANS streams; the encoder computes the context from the anchors exactly as the decoder will see them
(decompress(compress(.))), so the two sides use identical entropy parameters.
Training: rate from the noisy-latent likelihood (as CompressAI); the synthesis and the context read STE-rounded values
round(y - mu) + mu, the same values the decoder reconstructs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import RawMSH


def ste_round(x):
    return (torch.round(x) - x).detach() + x


def anchor_mask(h, w, device):
    i = torch.arange(h, device=device)[:, None]; j = torch.arange(w, device=device)[None, :]
    return ((i + j) % 2 == 0)[None, None]                     # (1, 1, h, w) bool


def squeeze(t):
    """(B, C, H, W) -> anchors (B, C, H, W/2), non-anchors (B, C, H, W/2). H and W even."""
    a = torch.empty_like(t[..., ::2]); n = torch.empty_like(t[..., ::2])
    a[..., 0::2, :] = t[..., 0::2, 0::2]; a[..., 1::2, :] = t[..., 1::2, 1::2]
    n[..., 0::2, :] = t[..., 0::2, 1::2]; n[..., 1::2, :] = t[..., 1::2, 0::2]
    return a, n


def unsqueeze(a, n):
    B, C, H, W2 = a.shape
    t = a.new_zeros(B, C, H, 2 * W2)
    t[..., 0::2, 0::2] = a[..., 0::2, :]; t[..., 1::2, 1::2] = a[..., 1::2, :]
    t[..., 0::2, 1::2] = n[..., 0::2, :]; t[..., 1::2, 0::2] = n[..., 1::2, :]
    return t


class CheckerboardConv(nn.Conv2d):
    """5x5 convolution that sees only the anchor neighbours of a non-anchor position (odd offsets from the centre)."""

    def __init__(self, cin, cout, k=5):
        super().__init__(cin, cout, k, padding=k // 2)
        m = torch.zeros(k, k); m[0::2, 1::2] = 1; m[1::2, 0::2] = 1
        self.register_buffer("mask", m[None, None])

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, padding=self.padding)


class RawCkbd(RawMSH):
    def __init__(self, N=128, M=192, planes=4):
        super().__init__(N, M, planes)
        self.context_prediction = CheckerboardConv(M, 2 * M)
        self.entropy_parameters = nn.Sequential(
            nn.Conv2d(4 * M, 10 * M // 3, 1), nn.LeakyReLU(inplace=True),
            nn.Conv2d(10 * M // 3, 8 * M // 3, 1), nn.LeakyReLU(inplace=True),
            nn.Conv2d(8 * M // 3, 2 * M, 1))

    def _params(self, hyper, ctx):
        s, m = self.entropy_parameters(torch.cat([hyper, ctx], 1)).chunk(2, 1)
        return s, m

    def forward(self, x):
        y = self.g_a(x)
        z = self.h_a(y)
        z_hat, z_lik = self.entropy_bottleneck(z)
        hyper = self.h_s(z_hat)
        am = anchor_mask(*y.shape[-2:], y.device)
        s_a, m_a = self._params(hyper, torch.zeros_like(hyper))
        y_anchor = (ste_round(y - m_a) + m_a) * am
        s_n, m_n = self._params(hyper, self.context_prediction(y_anchor))
        scales, means = torch.where(am, s_a, s_n), torch.where(am, m_a, m_n)
        _, y_lik = self.gaussian_conditional(y, scales, means=means)
        x_hat = self.g_s(ste_round(y - means) + means)
        return {"x_hat": x_hat, "likelihoods": {"y": y_lik, "z": z_lik}}

    def compress(self, x):
        y = self.g_a(x)
        z = self.h_a(y)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        hyper = self.h_s(z_hat)
        gc = self.gaussian_conditional
        s_a, m_a = self._params(hyper, torch.zeros_like(hyper))
        ya, yn = squeeze(y); sa, _ = squeeze(s_a); ma, _ = squeeze(m_a)
        ia = gc.build_indexes(sa)
        a_strings = gc.compress(ya, ia, means=ma)
        ya_hat = gc.decompress(a_strings, ia, means=ma)        # what the decoder will have
        y_anchor = unsqueeze(ya_hat, torch.zeros_like(ya_hat))
        s_n, m_n = self._params(hyper, self.context_prediction(y_anchor))
        _, sn = squeeze(s_n); _, mn = squeeze(m_n)
        n_strings = gc.compress(yn, gc.build_indexes(sn), means=mn)
        return {"strings": [a_strings, n_strings, z_strings], "shape": z.size()[-2:]}

    def decompress(self, strings, shape):
        a_strings, n_strings, z_strings = strings
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape)
        hyper = self.h_s(z_hat)
        gc = self.gaussian_conditional
        s_a, m_a = self._params(hyper, torch.zeros_like(hyper))
        sa, _ = squeeze(s_a); ma, _ = squeeze(m_a)
        ya_hat = gc.decompress(a_strings, gc.build_indexes(sa), means=ma)
        y_anchor = unsqueeze(ya_hat, torch.zeros_like(ya_hat))
        s_n, m_n = self._params(hyper, self.context_prediction(y_anchor))
        _, sn = squeeze(s_n); _, mn = squeeze(m_n)
        yn_hat = gc.decompress(n_strings, gc.build_indexes(sn), means=mn)
        x_hat = self.g_s(unsqueeze(ya_hat, yn_hat)).clamp_(0, 1)
        return {"x_hat": x_hat}
