"""CPU checks of RAW-JointGAD v0 (rawcodec/jointgad.py, rawdet/models.py). openmmlab env, from paper2_raw_codec/:
    OMP_NUM_THREADS=4 nice -n 10 ~/miniconda3/envs/openmmlab/bin/python tools/test_jointgad.py [ckbd|charm]
1. MuZone4 starts as paper 1's core (same scalars) and keeps planes separate.
2. Latent codec: real bitstreams decode deterministically; every y_hat is within 0.5 of y around its mean (rounding only).
3. Detector loss on a synthetic batch (4 planes, boxes, noise metadata), backward.
4. Gradient routing: the codec loss reaches codec + stem + MuZone4 and not stages 1-4. The detection loss: path S, stem + stages,
   not the codec; path R (default), also the codec's quantisation step (log_step), and never the entropy model or the synthesis.
5. Path R at inference: the stages read exactly the bitstream decoder's y_hat * step (what the receiver has).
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

CTX = sys.argv[1] if len(sys.argv) > 1 else "ckbd"; print("context:", CTX)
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
m.backbone.codec = dict(context=CTX)
m.backbone.path = "S"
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
res.append(ok(not g_det["codec"] and g_det["stem"] and g_det["layer1"], f"path S: detection loss reaches stem + stages, not the codec: {g_det}"))

# 4b: path R
m.backbone.path = "R"
torch.manual_seed(0); det = MODELS.build(m); det.init_weights(); bb = det.backbone; det.train()
def grads_r(loss):
    det.zero_grad(set_to_none=True); loss.backward(retain_graph=True)
    has = lambda ps: any(p.grad is not None and p.grad.abs().sum() > 0 for p in ps)
    c = bb.codec
    return dict(step=has([c.log_step]), entropy=has([p for n, p in c.named_parameters() if not n.startswith(("g_s", "log_step"))]),
                synth=has(c.g_s.parameters()), stem=has(bb.conv1.parameters()), muzone=has(bb.muzone.parameters()),
                layer1=has(bb.layer1.parameters()))
losses = det.loss(inp, ds)
tot, logs = det.parse_losses(losses)
res.append(ok(torch.isfinite(tot).item(), "path R: detector loss finite: " + ", ".join(f"{k} {float(v):.3f}" for k, v in logs.items())))
g = grads_r(sum(sum(v) if isinstance(v, (list, tuple)) else v for k, v in det.loss(inp, ds).items() if k.startswith("loss_") and k not in
                ("loss_codec", "loss_uncert", "loss_aux")))
res.append(ok(g["step"] and g["stem"] and g["muzone"] and g["layer1"] and not g["entropy"] and not g["synth"],
              f"path R: detection loss reaches the codec step, stem, MuZone4 and stages; not the entropy model or synthesis: {g}"))
g = grads_r(det.loss(inp, ds)["loss_codec"])
res.append(ok(g["step"] and g["entropy"] and g["synth"] and g["stem"] and not g["layer1"], f"path R: codec loss reaches codec/stem only: {g}"))

# 5: path R at inference = what the bitstream decoder gives
bb.eval(); bb.update()
xin = torch.rand(1, 4, 64, 96) * 0.3
with torch.no_grad():
    f0 = bb.stem_f0(xin); fh = bb.codec(f0, synth=False)["f0_hat"]
    c = bb.codec.compress(f0); dec = bb.codec.decompress(c["strings"], c["shape"])
    ref = dec["y_hat"] * torch.exp(bb.codec.log_step)
err = float((fh - ref).abs().max())
res.append(ok(err < 1e-4, f"path R at inference: stages read the decoder's F0_hat (max difference {err:.2e})"))
with torch.no_grad():
    outs = bb(xin)
res.append(ok(len(outs) == 4 and bb.codec_out is None, "path R at inference: backbone runs on F0_hat, no training outputs kept"))
# 6: G1a baseline (use_codec=False): same detector, no codec, detection loss only
m.backbone.path = "S"; m.backbone.use_codec = False; m.uncertainty = False
torch.manual_seed(0); det = MODELS.build(m); det.init_weights(); det.train()
losses = det.loss(inp, ds)
res.append(ok(det.backbone.codec is None and set(losses) == {"loss_cls", "loss_bbox"},
              f"G1a baseline: no codec, detection loss only: {sorted(losses)}"))
det.zero_grad(set_to_none=True); det.parse_losses(losses)[0].backward()
res.append(ok(det.backbone.conv1.weight.grad is not None and det.backbone.muzone.rho.grad is not None,
              "G1a baseline: detection loss trains the stem and MuZone4"))
print("ALL PASS" if all(res) else "SOME FAILED")
