"""CPU checks of RAW-JointGAD v0 (rawcodec/jointgad.py, rawdet/models.py). openmmlab env, from paper2_raw_codec/:
    OMP_NUM_THREADS=4 nice -n 10 ~/miniconda3/envs/openmmlab/bin/python tools/test_jointgad.py
1. MuZone4 starts as paper 1's core (same scalars) and keeps planes separate.
2. Latent codec: real bitstreams decode deterministically; every y_hat is within 0.5 of y around its mean (rounding only).
3. Detector loss on a synthetic batch (4 planes, boxes, noise metadata), backward.
4. Gradient routing: the codec loss reaches codec + stem + MuZone4 and not stages 1-4; the detection loss does not reach the codec.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from mmengine.config import Config
from mmengine.structures import InstanceData
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmdet.utils import register_all_modules

import rawdet.models  # noqa: F401
from rawcodec.jointgad import MuZone4

torch.manual_seed(0); register_all_modules()
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c
res = []

# 1
mz = MuZone4(); x = torch.rand(1, 4, 32, 32); y = mz(x)
x2 = x.clone(); x2[:, 0] = torch.rand(32, 32)
res.append(ok(torch.allclose(mz(x2)[:, 1:], y[:, 1:], atol=1e-6), "MuZone4: changing plane R leaves G1, G2, B unchanged (per-plane ops)"))
res.append(ok(sum(p.numel() for p in mz.parameters()) == 7, "MuZone4: 7 trainable scalars"))

# 2
cfg = Config.fromfile(os.path.join(os.path.dirname(__file__), "..", "..", "ECCV_RAW_Adapter", "mmdetection_github", "configs",
                                   "_base_", "models", "retinanet_r50_fpn.py"))
m = cfg.model
m.type = "RawJointGADRetinaNet"; m.lmbda = 0.01
m.data_preprocessor = dict(type="DetDataPreprocessor", mean=[0.0], std=[1.0], bgr_to_rgb=False, pad_size_divisor=32)
m.backbone.type = "RawJointGADResNet"; m.backbone.stem_from = None; m.backbone.init_cfg = None; m.backbone.frozen_stages = -1   # the stem is the latent: it must train
m.bbox_head.num_classes = 3
det = MODELS.build(m); det.init_weights()
bb = det.backbone
bb.eval(); bb.update()
f0 = bb.stem_f0(torch.rand(1, 4, 64, 96))
c = bb.codec.compress(f0); dd = bb.codec.decompress(c["strings"], c["shape"]); dd2 = bb.codec.decompress(c["strings"], c["shape"])
yv = f0 / torch.exp(bb.codec.log_step)
nbytes = sum(len(s) for part in c["strings"] for s in part)
res.append(ok(torch.equal(dd["y_hat"], dd2["y_hat"]), f"latent codec: decoding is deterministic ({nbytes} bytes for a 64x96 packed crop)"))
res.append(ok(float((dd["y_hat"] - yv).abs().max()) <= 0.5 + 1e-4, f"latent codec: max |y_hat - y| = {float((dd['y_hat'] - yv).abs().max()):.3f} "
              "(rounding around the mean only)"))
res.append(ok(dd["x_hat"].shape == (1, 4, 64, 96), "latent codec: x_hat has the 4-plane packed shape"))

# 3
det.train()
def sample(h, w):
    s = DetDataSample(metainfo=dict(img_shape=(h, w), pad_shape=(h, w), ori_shape=(h, w), scale_factor=(1.0, 1.0),
                                    noise=[dict(a=0.5, b=20.0)] * 4, black=600, white=16383))
    s.gt_instances = InstanceData(bboxes=torch.tensor([[10.0, 12.0, 60.0, 70.0], [80.0, 20.0, 120.0, 90.0]]),
                                  labels=torch.tensor([0, 2]))
    return s
inp = torch.rand(2, 4, 128, 160) * 0.3
ds = [sample(128, 160), sample(120, 150)]
losses = det.loss(inp, ds)
tot, logs = det.parse_losses(losses)
res.append(ok(torch.isfinite(tot).item(), "detector loss finite: " + ", ".join(f"{k} {float(v):.3f}" for k, v in logs.items())))

# 4
def grads(loss):
    det.zero_grad(set_to_none=True); loss.backward(retain_graph=True)
    has = lambda mod: any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())
    return dict(codec=has(bb.codec.g_s), stem=has(bb.conv1), muzone=has(bb.muzone), layer1=has(bb.layer1), layer4=has(bb.layer4))
losses = det.loss(inp, ds)
g_cod = grads(losses["loss_codec"])
res.append(ok(g_cod["codec"] and g_cod["stem"] and g_cod["muzone"] and not g_cod["layer1"] and not g_cod["layer4"],
              f"codec loss reaches codec/stem/muzone only: {g_cod}"))
losses = det.loss(inp, ds)
g_det = grads(sum(sum(v) if isinstance(v, (list, tuple)) else v for k, v in losses.items() if k.startswith("loss_") and k not in
                  ("loss_codec", "loss_uncert", "loss_aux")))
res.append(ok(not g_det["codec"] and g_det["stem"] and g_det["layer1"], f"detection loss reaches stem + stages, not the codec: {g_det}"))
print("ALL PASS" if all(res) else "SOME FAILED")
