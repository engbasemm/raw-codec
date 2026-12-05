"""Supervisor review v1.2, N6, follow-up to tools/cross_device.py: does float64 for row I's L2 entropy-parameter network make a
GPU-written stream decodable on the CPU? Same inputs as cross_device.py (GPU-decoded L1, each side recomputes residual bins and
sigma features). Usage: python tools/cross_device_fp64.py {32|64} [n_files]. Output evidence/cross_device_fp<32|64>.json.
"""
import json, os, sys; sys.path.insert(0, os.getcwd())
import numpy as np, torch
import rawcodec.l2f as L
from rawcodec.l1_any import load_l1
from rawcodec.eval_l1 import pad32
from rawcodec.train_l2 import KS, Tables, residuals
from rawcodec.l2f import ARCHS, sigma_feature
DT = torch.float64 if sys.argv[1] == "64" else torch.float32
orig = L.L2SpatialF.features
L.L2SpatialF.features = staticmethod(lambda *a: orig(*a).to(DT))
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
data = "/media/PortableHDD/06_Datasets/rawpixls_cc0_packed"; meta = json.load(open(data + "/meta.json"))
stems = [s for s, m in sorted(meta.items()) if m["split"] == "val"][: int(sys.argv[2]) if len(sys.argv) > 2 else 6]
ck = torch.load("runs/l2spf_on_l1_lin_l0.05_s0_50k_s0/last.pth", map_location="cpu"); a = ck["args"]
l2 = {}
for d in ("cuda", "cpu"):
    m = ARCHS[a["arch"]](a["channels"], a["blocks"]); m.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith("cond.")}, strict=False)
    m.to(d).to(DT).eval(); m.cond.update(); l2[d] = m
tabs = {d: Tables([meta[s] for s in stems], d) for d in ("cuda", "cpu")}
net, comp, _, _ = load_l1("runs/l1_lin_l0.05_s0/last.pth", "cuda")
rows = []
with torch.no_grad():
  for fid, stem in enumerate(stems):
    mm = meta[stem]; P = np.load(os.path.join(data, mm["crops"][0])).astype(np.float32)[:, :512, :512]
    black, rng = mm["black"], mm["white"] - mm["black"]
    tp, (h, w) = pad32(comp.fwd(torch.from_numpy(np.clip((P - black) / rng, 0, 1))[None].cuda()))
    enc = net.compress(tp); xg = net.decompress(enc["strings"], enc["shape"])["x_hat"][..., :h, :w]
    XHg = np.clip(np.rint(comp.inv(xg.clamp(0, 1)).cpu().numpy() * rng + black), 0, mm["white"])[0].astype(np.float32)
    for k in KS:
        ks = torch.tensor([k]); side = {}
        for d in ("cuda", "cpu"):
            XH = torch.from_numpy(XHg)[None].to(d); dd, logw, _ = residuals(tabs[d], torch.from_numpy(P)[None].to(d), XH, [fid], ks)
            logw = torch.cat([logw, sigma_feature(tabs[d], XH, [fid], logw)], 1)
            side[d] = (dd, logw.to(DT), ((XH - black) / (mm["white"] - black)).to(DT))
        s = l2["cuda"].compress(side["cuda"][2], side["cuda"][1], ks.cuda(), side["cuda"][0])
        out = l2["cpu"].decompress(s, side["cpu"][2], side["cpu"][1], ks)
        print(sys.argv[1], stem[:25], k, "wrong %.4f" % float((out != side["cpu"][0]).float().mean()), "bytes", sum(len(x) for x in s), flush=True)
        rows.append(dict(file=stem, k=k, frac_wrong=float((out != side["cpu"][0]).float().mean()), bytes=sum(len(x) for x in s)))
json.dump(dict(dtype=sys.argv[1], torch=torch.__version__, cuda=torch.version.cuda, rows=rows,
               n_fail=sum(r["frac_wrong"] > 0 for r in rows), n=len(rows), produced_by="tools/cross_device_fp64.py"),
          open(f"evidence/cross_device_fp{sys.argv[1]}.json", "w"), indent=1)
