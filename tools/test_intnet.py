"""Tests of the integer L2 coder (rawcodec/intnet.py), review v1.2 N6. openmmlab env, from paper2_raw_codec/:
    python tools/test_intnet.py [n_files]
On the first 512 tile of n val files and every k, with the GPU-written L1 reconstruction of runs/l1_lin_l0.05_s0 as given:
  1. the integer inputs (L1 features, log widths, log noise) computed on GPU and CPU are identical;
  2. a stream written on the GPU decodes exactly on the CPU and the reverse (no wrong symbol), and each side on itself;
  3. the cost: bytes of the integer coder against the float coder on the same tile (same device);
  4. range: every sum stays below 2^53, so the float64 convolutions are exact.
Writes evidence/intnet_l2_test.json.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from rawcodec.intnet import acc_ok, FA, convert, side_inputs
from rawcodec.l2f import ARCHS, sigma_feature
from rawcodec.train_l2 import KS, Tables, residuals

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
DATA = "/media/PortableHDD/06_Datasets/rawpixls_cc0_packed"; L1E = "runs/l1_lin_l0.05_s0/eval_val"
CK = "runs/l2spf_on_l1_lin_l0.05_s0_50k_s0/last.pth"
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
meta = json.load(open(os.path.join(DATA, "meta.json"))); stems = sorted(json.load(open(os.path.join(L1E, "l1.json")))["files"])[:N]
ck = torch.load(CK, map_location="cpu"); a = ck["args"]
fl = ARCHS[a["arch"]](a["channels"], a["blocks"]); fl.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith("cond.")}, strict=False)
fl.eval(); fl.cond.update()
im = {"cpu": convert(fl)}; im["cuda"] = convert(fl).cuda(); im["cuda"].cond = fl.cond
fl_g = fl.cuda(); tab = Tables([meta[s] for s in stems], "cuda")
rows, ok_all = [], True
with torch.no_grad():
    for fid, stem in enumerate(stems):
        m = meta[stem]
        P = torch.from_numpy(np.load(os.path.join(DATA, m["crops"][0])).astype(np.float64)[:, :512, :512])[None]
        XH = torch.from_numpy(np.load(os.path.join(L1E, f"{stem}_l1.npy")).astype(np.float64)[:, :512, :512])[None]
        for k in KS:
            side = {}
            for dv in ("cuda", "cpu"):
                Pd, XHd = P.to(dv), XH.to(dv)
                d, wd, _ = side_inputs(m, k, Pd, XHd)
                xh, aux = im[dv].inputs(XHd, float(m["black"]), float(m["white"]), m["noise"], wd)
                side[dv] = (d, xh, aux)
            same_in = all(torch.equal(side["cuda"][i].cpu(), side["cpu"][i]) for i in range(3))
            r = dict(file=stem, k=k, inputs_equal=same_in)
            for src, dst in (("cuda", "cpu"), ("cpu", "cuda"), ("cuda", "cuda"), ("cpu", "cpu")):
                d, xh, aux = side[src]
                s = im[src].compress(xh, aux, k, d)
                out = im[dst].decompress(s, side[dst][1], side[dst][2], k)
                r[f"{src}_to_{dst}_wrong"] = int((out.cpu() != side[dst][0].cpu()).sum())
                if src == "cuda" and dst == "cpu":
                    r["int_bytes"] = sum(len(x) for x in s)
            # float coder on the same tile (GPU), for the cost of the conversion
            Pf, XHf = P.float().cuda(), XH.float().cuda(); ks = torch.tensor([k])
            d, logw, _ = residuals(tab, Pf, XHf, [fid], ks)
            logw = torch.cat([logw, sigma_feature(tab, XHf, [fid], logw)], 1)
            xh_n = (XHf - m["black"]) / (m["white"] - m["black"])
            r["float_bytes"] = sum(len(x) for x in fl_g.compress(xh_n, logw, ks.cuda(), d))
            ok_all &= same_in and all(r[f"{a_}_to_{b_}_wrong"] == 0 for a_, b_ in (("cuda", "cpu"), ("cpu", "cuda"), ("cuda", "cuda"), ("cpu", "cpu")))
            rows.append(r); print(r, flush=True)
worst, exact = acc_ok()
tot_i = sum(r["int_bytes"] for r in rows); tot_f = sum(r["float_bytes"] for r in rows)
out = dict(n_files=N, tile=512, fa=FA, rows=rows, all_exact_cross_device=bool(ok_all), worst_sum=worst, sums_below_2p53=exact,
           int_over_float_bytes_pct=100 * (tot_i / tot_f - 1), torch=torch.__version__, cuda=torch.version.cuda,
           produced_by="tools/test_intnet.py")
json.dump(out, open("evidence/intnet_l2_test.json", "w"), indent=1)
print(("PASS" if ok_all else "FAIL") + f": cross-device exact on {len(rows)} file-k cases; integer coder {out['int_over_float_bytes_pct']:+.2f} % bytes "
      f"vs float; worst sum {worst:.3g} ({'< 2^53' if exact else 'OVER 2^53'})")
