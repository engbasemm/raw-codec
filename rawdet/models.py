"""RAW-JointGAD in MMDetection (PLAN 2a): backbone and detector. Load with custom_imports=dict(imports=['rawdet.models']) and
paper2_raw_codec on PYTHONPATH (openmmlab env).

RawJointGADResNet: ResNet with a 4-plane input. MuZone4 -> stem -> F0 -> LatentCodec (L1: rate, x_hat, F0_hat). Stages 1-4
  read F0_hat (path='R', default: the detector at the receiver, on the decoded L1; the detection loss reaches the codec's step,
  the stem and MuZone4) or F0 (path='S': on board, before coding). The stem's 3-channel pretrained kernel is spread over the planes as (R, G/2, G/2, B).
RawJointGADRetinaNet: RetinaNet whose loss adds the codec terms, balanced by learned uncertainties (Kendall et al. 2018):
  L = exp(-s_det) L_det + exp(-s_cod) (R + lambda D_noise) + s_det + s_cod, plus the entropy bottleneck's auxiliary loss
  (which reaches only its quantiles). R in bits per sensor pixel; D_noise = mean(((x_hat - x) / sigma(x))^2) over the valid
  (unpadded) area, sigma from the per-file noise fit carried in the data sample's metainfo (noise, black, white).
use_codec=False (backbone) gives the uncompressed-RAW baseline of gate G1a: the same detector without the codec, loss = L_det.
The pipeline must not resize: the noise model and the Bayer grid hold only at native resolution (crop instead).
"""
import math
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from mmdet.registry import MODELS  # noqa: E402
from mmdet.models.backbones.resnet import ResNet  # noqa: E402
from mmdet.models.detectors.retinanet import RetinaNet  # noqa: E402

from rawcodec.jointgad import LatentCodec, MuZone4, rate_bpp, sigma_map  # noqa: E402

SCALES = torch.exp(torch.linspace(math.log(0.11), math.log(256.0), 64)).tolist()


@MODELS.register_module()
class RawJointGADResNet(ResNet):
    def __init__(self, codec=None, muzone=True, stem_from="torchvision://resnet50", path="R", use_codec=True, **kwargs):
        kwargs.pop("in_channels", None)
        assert kwargs.get("frozen_stages", -1) < 0, "the stem is the L1 latent and must train: set frozen_stages=-1"
        super().__init__(in_channels=4, **kwargs)
        self.muzone = MuZone4() if muzone else nn.Identity()
        # use_codec=False: the uncompressed-RAW baseline of gate G1a (same MuZone4, stem and stages; the stages read F0; no codec)
        self.codec = LatentCodec(M=self.stem_channels if hasattr(self, "stem_channels") else 64, **(codec or {})) if use_codec else None
        self.stem_from = stem_from
        assert path in ("R", "S"), path
        assert use_codec or path == "S", "without a codec the stages read F0: path='S'"
        self.path = path
        self.codec_out = None

    def init_weights(self):
        super().init_weights()                                   # conv1 (3 -> 4 channels) is skipped there as a size mismatch
        if self.stem_from:
            from mmengine.runner.checkpoint import CheckpointLoader
            sd = CheckpointLoader.load_checkpoint(self.stem_from, map_location="cpu")
            sd = sd.get("state_dict", sd)
            w = sd["conv1.weight"]                               # (64, 3, 7, 7), RGB
            with torch.no_grad():
                self.conv1.weight.copy_(torch.cat([w[:, :1], w[:, 1:2] / 2, w[:, 1:2] / 2, w[:, 2:3]], 1))

    def update(self):
        if self.codec is None:
            return
        self.codec.gaussian_conditional.update_scale_table(SCALES)
        self.codec.entropy_bottleneck.update(force=True)

    def stem_f0(self, x):
        return self.maxpool(self.relu(self.norm1(self.conv1(self.muzone(x)))))

    def forward(self, x):
        f0 = self.stem_f0(x)
        co = self.codec(f0, synth=self.training) if self.codec is not None and (self.training or self.path == "R") else None
        self.codec_out = co if self.training else None
        outs = []
        h = co["f0_hat"] if self.path == "R" else f0
        for i, name in enumerate(self.res_layers):
            h = getattr(self, name)(h)
            if i in self.out_indices:
                outs.append(h)
        return tuple(outs)


@MODELS.register_module()
class RawJointGADRetinaNet(RetinaNet):
    def __init__(self, lmbda=0.01, uncertainty=True, aux_weight=1.0, **kwargs):
        super().__init__(**kwargs)
        self.lmbda, self.uncertainty, self.aux_weight = lmbda, uncertainty, aux_weight
        self.log_var = nn.Parameter(torch.zeros(2))              # s_det, s_codec

    def codec_terms(self, batch_inputs, batch_data_samples):
        co = self.backbone.codec_out
        metas = [d.metainfo for d in batch_data_samples]
        x = batch_inputs
        B, P, H, W = x.shape
        x_hat = co["x_hat"]
        sig = sigma_map(x, [m["noise"] for m in metas], [m["black"] for m in metas], [m["white"] for m in metas])
        valid = torch.zeros(B, 1, H, W, device=x.device)
        for i, m in enumerate(metas):
            h, w = m["img_shape"][:2]
            valid[i, :, :h, :w] = 1
        d = ((((x_hat - x) / sig) ** 2) * valid).sum() / (valid.sum() * P)
        r = rate_bpp(co["likelihoods"], B * P * H * W)            # P planes at the packed grid = P sensor pixels per position
        return r, d

    def loss(self, batch_inputs, batch_data_samples):
        feats = self.extract_feat(batch_inputs)
        det = self.bbox_head.loss(feats, batch_data_samples)
        if self.backbone.codec is None:                           # G1a baseline: detection loss only
            return det
        r, d = self.codec_terms(batch_inputs, batch_data_samples)
        s_det, s_cod = (self.log_var[0], self.log_var[1]) if self.uncertainty else (self.log_var.new_zeros(()),) * 2
        w_det = torch.exp(-s_det)
        out = {k: ([w_det * t for t in v] if isinstance(v, (list, tuple)) else w_det * v) for k, v in det.items()}
        out["loss_codec"] = torch.exp(-s_cod) * (r + self.lmbda * d)
        if self.uncertainty:
            out["loss_uncert"] = s_det + s_cod
        out["loss_aux"] = self.aux_weight * self.backbone.codec.entropy_bottleneck.loss()
        out["bpp"] = r.detach(); out["d_noise"] = d.detach()      # logged, not summed (no 'loss' in the name)
        return out
