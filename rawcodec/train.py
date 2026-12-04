"""Trains the L1 RAW codec (RawMSH) on packed RGGB crops. Run it through tools/run_job.py (machine lock + thermal watchdog).

loss = bpp + lambda * D,   D = mean(((x_hat - x) / sigma(x))^2) in the LINEAR normalised domain, i.e. squared error in units of the
image's own noise (the quantity the near-lossless bound is stated in). bpp = estimated bits per SENSOR pixel from the likelihoods
(training only; reported rates come from real bitstreams, eval).
Validation (fixed crops, no augmentation, every --val-every iterations and at the end) logs bpp, D, the fraction of pixels with
|err| > sigma, and PSNR on the linear RAW. The LAST checkpoint is the one used (paper 1's rule); no best-on-validation selection.

    python -m rawcodec.train --data /media/PortableHDD/06_Datasets/rawpixls_cc0_packed --out runs/<name> --lmbda 0.01 --mu 0 --seed 0
"""
import argparse, json, math, os, random, time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PackedRaw
from .ckbd import RawCkbd
from .model import Compander, RawMSH, bpp

MODELS = {"msh": RawMSH, "ckbd": RawCkbd}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def worker_init(i):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)


def step_metrics(net, comp, x, sig):
    out = net(comp.fwd(x))
    xh = comp.inv(out["x_hat"].clamp(0, 1))
    n_sensor = x.numel()                                  # 4 planes x H x W = sensor pixels
    r = bpp(out["likelihoods"], n_sensor)
    e = (xh - x) / sig
    return r, (e ** 2).mean(), e, xh


@torch.no_grad()
def validate(net, comp, loader, dev):
    net.eval(); R = D = O = P = n = 0.0
    for x, sig in loader:
        x, sig = x.to(dev), sig.to(dev)
        r, d, e, xh = step_metrics(net, comp, x, sig)
        R += r.item(); D += d.item(); O += (e.abs() > 1).float().mean().item()
        P += (10 * torch.log10(1 / ((xh - x) ** 2).mean().clamp_min(1e-12))).item(); n += 1
    net.train()
    return dict(bpp=R / n, D_noise=D / n, frac_over_sigma=O / n, psnr_lin=P / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lmbda", type=float, default=0.01); ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--N", type=int, default=128); ap.add_argument("--M", type=int, default=192)
    ap.add_argument("--iters", type=int, default=100000); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=224); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-every", type=int, default=5000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", choices=sorted(MODELS), default="msh")
    g = ap.parse_args()
    os.makedirs(g.out, exist_ok=True)
    json.dump(vars(g), open(os.path.join(g.out, "args.json"), "w"), indent=1)
    seed_all(g.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = PackedRaw(g.data, "train", crop=g.crop, augment=True)
    va = PackedRaw(g.data, "val", crop=g.crop, augment=False)
    gen = torch.Generator(); gen.manual_seed(g.seed)
    tl = DataLoader(tr, batch_size=g.batch, shuffle=True, num_workers=g.workers, drop_last=True, generator=gen,
                    worker_init_fn=worker_init, persistent_workers=g.workers > 0)
    seed_all(1234)                                        # validation crops are the same for every run
    vl = DataLoader(va, batch_size=g.batch, shuffle=False, num_workers=0)
    vl_fixed = [b for b in vl]
    seed_all(g.seed)
    net = MODELS[g.model](g.N, g.M).to(dev)
    comp = Compander(g.mu)
    main_p = [p for n, p in net.named_parameters() if not n.endswith(".quantiles")]
    aux_p = [p for n, p in net.named_parameters() if n.endswith(".quantiles")]
    opt = torch.optim.Adam(main_p, lr=g.lr); aux = torch.optim.Adam(aux_p, lr=1e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(g.iters * 0.8), int(g.iters * 0.95)], 0.1)
    logf = open(os.path.join(g.out, "log.jsonl"), "a")
    it, t0 = 0, time.time()
    print(f"train crops {len(tr)}, val crops {len(va)}, device {dev}", flush=True)
    while it < g.iters:
        for x, sig in tl:
            x, sig = x.to(dev, non_blocking=True), sig.to(dev, non_blocking=True)
            r, d, _, _ = step_metrics(net, comp, x, sig)
            loss = r + g.lmbda * d
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(main_p, 1.0); opt.step(); sched.step()
            al = net.aux_loss(); aux.zero_grad(); al.backward(); aux.step()
            it += 1
            if it % 100 == 0:
                rec = dict(it=it, loss=loss.item(), bpp=r.item(), D_noise=d.item(), aux=al.item(), sec=round(time.time() - t0))
                logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
            if it % g.val_every == 0 or it == g.iters:
                v = validate(net, comp, vl_fixed, dev); v.update(it=it, split="val")
                logf.write(json.dumps(v) + "\n"); logf.flush(); print(v, flush=True)
            if it >= g.iters:
                break
    net.update(force=True)
    torch.save(dict(state=net.state_dict(), args=vars(g), it=it), os.path.join(g.out, "last.pth"))
    open(os.path.join(g.out, "DONE"), "w").write(json.dumps(dict(it=it)))
    print("done", flush=True)


if __name__ == "__main__":
    main()
