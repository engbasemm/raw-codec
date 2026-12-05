"""Stage 1 of RAW-JointGAD (PLAN 2a): rate-distortion pre-training of the L1 path on raw.pixls.us crops (no labels):
MuZone4 -> ResNet-50 stem (ImageNet, spread over the 4 planes) -> F0 -> LatentCodec -> x_hat. Loss = bpp + lambda * D_noise,
D_noise = mean(((x_hat - x) / sigma(x))^2), sigma from each file's noise fit. Only MuZone4, the stem and the codec train; the
detector stages are not built here. The checkpoint initialises the joint detection stage on PASCAL RAW (rawdet/models.py).
Run through tools/run_job.py; design choices on the val split only.

    python -m rawcodec.train_jointgad_codec --data <packed> --out runs/<name> --lmbda 0.05 --iters 50000 --seed 0 [--context charm]
"""
import argparse, json, math, os, random, time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PackedRaw
from .jointgad import LatentCodec, MuZone4, rate_bpp

SCALES = torch.exp(torch.linspace(math.log(0.11), math.log(256.0), 64)).tolist()


class CodecPath(torch.nn.Module):
    """MuZone4 + the ResNet-50 stem (conv 7x7 s2 4->64, BN, ReLU, max-pool) + LatentCodec; same layers and names as
    rawdet.models.RawJointGADResNet, so the weights load there (muzone.*, conv1.*, bn1 -> norm1, codec.*)."""

    def __init__(self, stem_from="torchvision://resnet50", codec=None):
        super().__init__()
        self.muzone = MuZone4()
        self.conv1 = torch.nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(64)
        self.pool = torch.nn.MaxPool2d(3, 2, 1)
        self.codec = LatentCodec(M=64, **(codec or {}))
        if stem_from:
            from mmengine.runner.checkpoint import CheckpointLoader
            sd = CheckpointLoader.load_checkpoint(stem_from, map_location="cpu")
            w = sd["conv1.weight"]
            with torch.no_grad():
                self.conv1.weight.copy_(torch.cat([w[:, :1], w[:, 1:2] / 2, w[:, 1:2] / 2, w[:, 2:3]], 1))
                for k in ("weight", "bias", "running_mean", "running_var"):
                    getattr(self.bn1, k).copy_(sd["bn1." + k])

    def f0(self, x):
        return self.pool(torch.relu(self.bn1(self.conv1(self.muzone(x)))))

    def forward(self, x):
        return self.codec(self.f0(x))

    def update(self):
        self.codec.gaussian_conditional.update_scale_table(SCALES)
        self.codec.entropy_bottleneck.update(force=True)


@torch.no_grad()
def validate(net, loader, dev):
    net.eval(); R = D = O = n = 0
    for x, sig in loader:
        x, sig = x.to(dev), sig.to(dev)
        out = net(x)
        xh = out["x_hat"].clamp(0, 1)
        R += rate_bpp(out["likelihoods"], x.numel()).item() * len(x)
        e = (xh - x) / sig.clamp_min(1e-6)
        D += (e ** 2).mean().item() * len(x); O += (e.abs() > 1).float().mean().item() * len(x); n += len(x)
    net.train()
    return dict(bpp=R / n, D_noise=D / n, frac_over_sigma=O / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lmbda", type=float, default=0.05); ap.add_argument("--iters", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--crop", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--stem-from", default="torchvision://resnet50")
    ap.add_argument("--context", default="ckbd", choices=("ckbd", "charm"))   # entropy-model context (LatentCodec)
    g = ap.parse_args()
    assert g.crop % 16 == 0, "F0 needs a grid divisible by 4 (hyper-analysis) and even (checkerboard): crop % 16 == 0"
    os.makedirs(g.out, exist_ok=True); json.dump(vars(g), open(os.path.join(g.out, "args.json"), "w"), indent=1)
    random.seed(g.seed); np.random.seed(g.seed); torch.manual_seed(g.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = CodecPath(g.stem_from or None, codec=dict(context=g.context)).to(dev)
    tr = PackedRaw(g.data, "train", crop=g.crop, augment=True)
    va = PackedRaw(g.data, "val", crop=g.crop, augment=False)
    gen = torch.Generator(); gen.manual_seed(g.seed)
    tl = DataLoader(tr, batch_size=g.batch, shuffle=True, num_workers=2, drop_last=True, generator=gen, persistent_workers=True)
    np.random.seed(1234); torch.manual_seed(1234)
    vfixed = [b for b in DataLoader(va, batch_size=g.batch, shuffle=False, num_workers=0)]
    np.random.seed(g.seed); torch.manual_seed(g.seed)
    main_p = [p for n, p in net.named_parameters() if not n.endswith(".quantiles")]
    aux_p = [p for n, p in net.named_parameters() if n.endswith(".quantiles")]
    opt = torch.optim.Adam(main_p, lr=g.lr); aux_opt = torch.optim.Adam(aux_p, lr=1e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(g.iters * 0.8), int(g.iters * 0.95)], 0.1)
    logf = open(os.path.join(g.out, "log.jsonl"), "a"); it, t0 = 0, time.time()
    print(f"train crops {len(tr)}, val crops {len(va)}, device {dev}", flush=True)
    while it < g.iters:
        for x, sig in tl:
            x, sig = x.to(dev, non_blocking=True), sig.to(dev, non_blocking=True)
            out = net(x)
            r = rate_bpp(out["likelihoods"], x.numel())
            d = (((out["x_hat"] - x) / sig.clamp_min(1e-6)) ** 2).mean()
            loss = r + g.lmbda * d
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(main_p, 1.0); opt.step(); sched.step()
            al = net.codec.entropy_bottleneck.loss(); aux_opt.zero_grad(); al.backward(); aux_opt.step()
            it += 1
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at step {it}")
            if it % 100 == 0:
                rec = dict(it=it, loss=loss.item(), bpp=r.item(), D_noise=d.item(), aux=al.item(), sec=round(time.time() - t0))
                logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
            if it % g.val_every == 0 or it == g.iters:
                v = validate(net, vfixed, dev); v.update(it=it, split="val"); logf.write(json.dumps(v) + "\n"); logf.flush(); print(v, flush=True)
            if it >= g.iters:
                break
    net.update()
    torch.save(dict(state=net.state_dict(), args=vars(g), it=it), os.path.join(g.out, "last.pth"))
    open(os.path.join(g.out, "DONE"), "w").write(json.dumps(dict(it=it)))
    print("done", flush=True)


if __name__ == "__main__":
    main()
