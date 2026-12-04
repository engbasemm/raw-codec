"""Trains the learned L2 layer (rawcodec/l2.py) on top of a FROZEN L1 checkpoint. Run it through tools/run_job.py.

Per batch: L1 decodes the crops (eval mode: rounded latents, as the receiver gets them); per crop a k is drawn from
{0, 0.25, 0.5, 1}; the index residual d = q_k(x) - q_k(x_l1) is formed with the file's own quantiser (bounds.py); the loss is the
estimated L2 bits per sensor pixel. Validation (fixed crops) reports the estimate per k; real bitstreams come from eval_l2_learned.
The last checkpoint is used.

    python -m rawcodec.train_l2 --l1 runs/<l1>/last.pth --data <packed> --out runs/<name> --seed 0 [--arch spatial] [--no-l1]
--arch spatial (4 Dec, default): in-plane spatial context (l2.L2Spatial); --arch plane: the first L2 (l2.L2Coder);
--arch spatialf (row H): l2f.L2SpatialF, fractional mean, Gaussian/Laplace mixture, the known noise as an input.
--no-l1: control without any L1: x_l1 is the black level everywhere, so d is the plain bin index and the L1 input is zero;
it measures what L1 adds over a learned index coder alone.
"""
import argparse, json, os, random, time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .bounds import bins_starts
from .ckbd import RawCkbd
from .data import PackedRaw
from .l2f import ARCHS, sigma_feature
from .model import Compander, RawMSH

MODELS = {"msh": RawMSH, "ckbd": RawCkbd}
KS = [0.0, 0.25, 0.5, 1.0]


def load_l1(path, dev):
    from .l1_any import load_l1 as _load        # msh, ckbd and JointGAD codec checkpoints (4 Dec)
    net, comp, a, _ = _load(path, dev)
    return net, comp, a


class Tables:
    """Bin starts per (file, plane, k), built once on first use, kept on the device."""

    def __init__(self, metas, dev):
        self.metas, self.dev, self.c = metas, dev, {}

    def get(self, fid, p, k):
        key = (fid, p, k)
        if key not in self.c:
            m = self.metas[fid]
            st, rp = bins_starts(k, m["noise"][p]["a"], m["noise"][p]["b"], m["black"], int(m["white"]))
            ends = np.append(st[1:], int(m["white"]) + 1)
            self.c[key] = (torch.from_numpy(st).to(self.dev), torch.from_numpy(np.log(ends - st).astype(np.float32)).to(self.dev),
                           torch.from_numpy(rp).to(self.dev))
        return self.c[key]


def residuals(tables, P, XH, fids, ks):
    """P, XH: (B,4,H,W) integer DN (float). Returns d, logw (B,4,H,W) and q(XH) for reconstruction."""
    d = torch.empty_like(P); logw = torch.empty_like(P); qh = torch.empty_like(P, dtype=torch.long)
    for b in range(P.shape[0]):
        for p in range(4):
            st, lw, _ = tables.get(int(fids[b]), p, float(ks[b]))
            q = torch.searchsorted(st, P[b, p].long().contiguous(), right=True) - 1
            qhb = torch.searchsorted(st, XH[b, p].long().contiguous(), right=True) - 1
            d[b, p] = (q - qhb).float(); logw[b, p] = lw[qhb]; qh[b, p] = qhb
    return d, logw, qh


@torch.no_grad()
def decode_l1(net, comp, x, metas, fids):
    if net is None:                                   # --no-l1 control: black level everywhere, zero L1 input
        black = torch.tensor([float(metas[int(f)]["black"]) for f in fids], device=x.device).view(-1, 1, 1, 1)
        return torch.zeros_like(x), black.expand_as(x).clone()
    xh = comp.inv(net(comp.fwd(x))["x_hat"].clamp(0, 1))
    black = torch.tensor([metas[int(f)]["black"] for f in fids], device=x.device).view(-1, 1, 1, 1)
    white = torch.tensor([float(metas[int(f)]["white"]) for f in fids], device=x.device).view(-1, 1, 1, 1)
    xdn = torch.minimum(torch.round(xh * (white - black) + black).clamp_min(0), white)
    return xh, xdn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1", default=None); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=50000); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=224); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-every", type=int, default=5000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--channels", type=int, default=64); ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--arch", default="spatial", choices=["plane", "spatial", "spatialf"]); ap.add_argument("--no-l1", action="store_true")
    ap.add_argument("--val-batches", type=int, default=0)                 # smoke tests only
    g = ap.parse_args()
    os.makedirs(g.out, exist_ok=True); json.dump(vars(g), open(os.path.join(g.out, "args.json"), "w"), indent=1)
    random.seed(g.seed); np.random.seed(g.seed); torch.manual_seed(g.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert g.no_l1 or g.l1, "--l1 or --no-l1"
    net, comp = (None, None) if g.no_l1 else load_l1(g.l1, dev)[:2]
    tr = PackedRaw(g.data, "train", crop=g.crop, augment=True, return_dn=True)
    va = PackedRaw(g.data, "val", crop=g.crop, augment=False, return_dn=True)
    meta = json.load(open(os.path.join(g.data, "meta.json")))
    ttab, vtab = Tables([meta[s] for s in tr.stems], dev), Tables([meta[s] for s in va.stems], dev)
    gen = torch.Generator(); gen.manual_seed(g.seed)
    tl = DataLoader(tr, batch_size=g.batch, shuffle=True, num_workers=2, drop_last=True, generator=gen, persistent_workers=True)
    np.random.seed(1234); torch.manual_seed(1234)
    vfixed = [b for b in DataLoader(va, batch_size=g.batch, shuffle=False, num_workers=0)]
    vfixed = vfixed[: g.val_batches or None]
    np.random.seed(g.seed); torch.manual_seed(g.seed)
    l2 = ARCHS[g.arch](g.channels, g.blocks).to(dev)
    kw = dict(sample=False) if g.arch in ("spatial", "spatialf") else {}
    sig = getattr(l2, "needs_sigma", False)
    opt = torch.optim.Adam(l2.parameters(), lr=g.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(g.iters * 0.8), int(g.iters * 0.95)], 0.1)
    logf = open(os.path.join(g.out, "log.jsonl"), "a"); it, t0 = 0, time.time()
    rng = np.random.default_rng(g.seed)

    def val():
        l2.eval(); acc = {k: [] for k in KS}
        with torch.no_grad():
            for x, _, P, fids in vfixed:
                x, P = x.to(dev), P.to(dev)
                xh, xdn = decode_l1(net, comp, x, vtab.metas, fids)
                for k in KS:
                    ks = torch.full((len(fids),), k)
                    d, logw, _ = residuals(vtab, P, xdn, fids, ks)
                    if sig: logw = torch.cat([logw, sigma_feature(vtab, xdn, fids, logw)], 1)
                    acc[k].append((l2(xh, logw, ks.to(dev), d, **kw).sum() / d.numel()).item())
        l2.train()
        return {f"val_bpp_k{k}": float(np.mean(v)) for k, v in acc.items()}

    print(f"train crops {len(tr)}, val crops {len(va)}, device {dev}", flush=True)
    while it < g.iters:
        for x, _, P, fids in tl:
            x, P = x.to(dev, non_blocking=True), P.to(dev, non_blocking=True)
            xh, xdn = decode_l1(net, comp, x, ttab.metas, fids)
            ks = torch.tensor(rng.choice(KS, len(fids)), dtype=torch.float32)
            d, logw, _ = residuals(ttab, P, xdn, fids, ks)
            if sig: logw = torch.cat([logw, sigma_feature(ttab, xdn, fids, logw)], 1)
            loss = l2(xh, logw, ks.to(dev), d).sum() / d.numel()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(l2.parameters(), 1.0); opt.step(); sched.step()
            it += 1
            if it % 100 == 0:
                rec = dict(it=it, bpp=loss.item(), sec=round(time.time() - t0)); logf.write(json.dumps(rec) + "\n"); logf.flush()
                print(rec, flush=True)
            if it % g.val_every == 0 or it == g.iters:
                v = val(); v.update(it=it, split="val"); logf.write(json.dumps(v) + "\n"); logf.flush(); print(v, flush=True)
            if it >= g.iters:
                break
    l2.cond.update()
    torch.save(dict(state=l2.state_dict(), args=vars(g), it=it), os.path.join(g.out, "last.pth"))
    open(os.path.join(g.out, "DONE"), "w").write(json.dumps(dict(it=it)))
    print("done", flush=True)


if __name__ == "__main__":
    main()
