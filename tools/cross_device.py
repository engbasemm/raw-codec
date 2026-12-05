"""Supervisor review v1.2, N6: cross-device decoding. Streams written on the GPU are decoded on the CPU (and the reverse), each side
computing its own inputs as a real receiver would (the CPU recomputes the noise tables, residual bins and sigma features from the
decoded L1 and the side information). Per file (val split, first 512 tile):
  L1 (hyperprior codec, runs/l1_lin_l0.05_s0): GPU-written bitstream decoded on CPU -> decoded x_hat equal to the GPU decode?
    max |difference| in DN, and whether the decoder raised.
  L2 (row I, runs/l2spf_on_l1_lin_l0.05_s0_50k_s0): given the SAME decoded L1 (the GPU's), each k: GPU-written stream decoded on CPU
    -> residual symbols equal? fraction of wrong symbols; and the reverse direction.
Output evidence/cross_device.json. Same machine, same library versions: torch, CUDA and cuDNN versions are recorded.
"""
import argparse, json, os, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from rawcodec.l1_any import load_l1, code_tile
from rawcodec.l2f import ARCHS, sigma_feature
from rawcodec.train_l2 import KS, Tables, residuals
from rawcodec.eval_l1 import pad32

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/media/PortableHDD/06_Datasets/rawpixls_cc0_packed")
ap.add_argument("--l1", default="runs/l1_lin_l0.05_s0/last.pth")
ap.add_argument("--l2", default="runs/l2spf_on_l1_lin_l0.05_s0_50k_s0/last.pth")
ap.add_argument("--files", type=int, default=6); ap.add_argument("--tile", type=int, default=512)
g = ap.parse_args()
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
meta = json.load(open(os.path.join(g.data, "meta.json")))
stems = [s for s, m in sorted(meta.items()) if m["split"] == "val"][: g.files]

nets = {d: load_l1(g.l1, d) for d in ("cuda", "cpu")}
ck = torch.load(g.l2, map_location="cpu"); a = ck["args"]
l2 = {}
for d in ("cuda", "cpu"):
    m = ARCHS[a.get("arch", "plane")](a["channels"], a["blocks"])
    m.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith("cond.")}, strict=False)
    m.to(d).eval(); m.cond.update(); l2[d] = m
tabs = {d: Tables([meta[s] for s in stems], d) for d in ("cuda", "cpu")}




rows = []
with torch.no_grad():
    for fid, stem in enumerate(stems):
        m = meta[stem]; T = g.tile
        P = np.load(os.path.join(g.data, m["crops"][0])).astype(np.float32)[:, :T, :T]
        black, rng = m["black"], m["white"] - m["black"]
        row = dict(file=stem, l1={}, l2={})
        # ---- L1
        xt = torch.from_numpy(np.clip((P - black) / rng, 0, 1))[None]
        net_g, comp, _, kind = nets["cuda"]; net_c = nets["cpu"][0]
        tp, (h, w) = pad32(comp.fwd(xt.cuda()))
        enc = net_g.compress(tp) if kind != "jg" else net_g.codec.compress(net_g.f0(tp))
        dec_g = net_g.decompress(enc["strings"], enc["shape"])["x_hat"]
        try:
            dec_c = net_c.decompress(enc["strings"], enc["shape"])["x_hat"]
            to_dn = lambda t: np.clip(np.rint(comp.inv(t.clamp(0, 1)).cpu().numpy() * rng + black), 0, m["white"])
            diff = np.abs(to_dn(dec_g[..., :h, :w].cpu()) - to_dn(dec_c[..., :h, :w]))
            row["l1"] = dict(raised=False, max_abs_dn=float(diff.max()), frac_px_differ=float((diff > 0).mean()))
        except Exception as e:
            row["l1"] = dict(raised=True, error=repr(e)[:200])
        XHg = np.clip(np.rint(comp.inv(dec_g[..., :h, :w].clamp(0, 1)).cpu().numpy() * rng + black), 0, m["white"])[0]
        # ---- L2 on the same decoded L1 (the GPU's)
        for k in KS:
            ks = torch.tensor([k]); side = {}
            for d in ("cuda", "cpu"):
                Pd = torch.from_numpy(P)[None].to(d); XH = torch.from_numpy(XHg.astype(np.float32))[None].to(d)
                dd, logw, qh = residuals(tabs[d], Pd, XH, [fid], ks)
                if getattr(l2[d], "needs_sigma", False):
                    logw = torch.cat([logw, sigma_feature(tabs[d], XH, [fid], logw)], 1)
                side[d] = (dd, logw, (XH - black) / (m["white"] - black))
            same_inputs = bool(torch.equal(side["cuda"][0].cpu(), side["cpu"][0]))
            res = dict(residuals_equal=same_inputs,
                       logw_max_diff=float((side["cuda"][1].cpu() - side["cpu"][1]).abs().max()))
            for src, dst in (("cuda", "cpu"), ("cpu", "cuda")):
                dd, logw, xh_n = side[src]
                s = l2[src].compress(xh_n, logw, ks.to(src), dd)
                ref = side[dst][0]
                try:
                    out = l2[dst].decompress(s, side[dst][2], side[dst][1], ks.to(dst))
                    res[f"{src}_to_{dst}"] = dict(raised=False, frac_wrong=float((out.cpu() != ref.cpu()).float().mean()),
                                                  bytes=sum(len(x) for x in s))
                except Exception as e:
                    res[f"{src}_to_{dst}"] = dict(raised=True, error=repr(e)[:200])
                same = l2[src].decompress(s, xh_n, logw, ks.to(src))
                res[f"{src}_self_ok"] = bool(torch.equal(same, dd))
            row["l2"][f"k{k}"] = res
        rows.append(row); print(json.dumps(row), flush=True)

out = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
           gpu=torch.cuda.get_device_name(0), l1=g.l1, l2=g.l2, tile=g.tile, rows=rows, produced_by="tools/cross_device.py")
json.dump(out, open("evidence/cross_device.json", "w"), indent=1)
