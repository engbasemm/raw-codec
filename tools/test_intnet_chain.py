"""End-to-end device independence of the integer codec (rawcodec/intnet.py), review v1.2 N6. openmmlab env:
    python tools/test_intnet_chain.py [n_files]
Per val file (first 512 tile) and k: the SENDER (GPU) codes L1 with IntMSH (runs/l1_lin_l0.05_s0) and L2 with the integer row-I
coder, using its own decoded L1; the RECEIVER (CPU) decodes L1, then L2, rebuilds the RAW and checks |x_hat - x| <= k sigma(x) on
every pixel. Also the reverse (CPU sender, GPU receiver). Reported: decoded L1 identical on both sides, wrong L2 symbols, bound
violations, and the bytes of the integer L1 and L2 against the float codec on the same tile.
Writes evidence/intnet_chain_test.json.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from rawcodec.intnet import acc_ok, FA, IntMSH, convert, side_inputs
from rawcodec.l1_any import load_l1, code_tile
from rawcodec.l2f import ARCHS
from rawcodec.model import pad32
from rawcodec.train_l2 import KS, bins_starts

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
DATA = "/media/PortableHDD/06_Datasets/rawpixls_cc0_packed"; T = 512
meta = json.load(open(os.path.join(DATA, "meta.json")))
stems = sorted(json.load(open("runs/l1_lin_l0.05_s0/eval_val/l1.json"))["files"])[:N]
l1f, comp, _, _ = load_l1("runs/l1_lin_l0.05_s0/last.pth", "cuda")
im1 = {"cpu": IntMSH(load_l1("runs/l1_lin_l0.05_s0/last.pth", "cpu")[0])}
im1["cuda"] = IntMSH(load_l1("runs/l1_lin_l0.05_s0/last.pth", "cpu")[0])
im1["cuda"].load_state_dict(im1["cpu"].state_dict()); im1["cuda"].to_device("cuda")        # same stored tables on both sides
for attr in ("_quantized_cdf", "_offset", "_cdf_length"):
    for mod in ("eb", "gc"):
        setattr(getattr(im1["cuda"], mod), attr, getattr(getattr(im1["cpu"], mod), attr).clone().cuda())
ck = torch.load("runs/l2spf_on_l1_lin_l0.05_s0_50k_s0/last.pth", map_location="cpu"); a = ck["args"]
fl = ARCHS[a["arch"]](a["channels"], a["blocks"]); fl.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith("cond.")}, strict=False)
fl.eval(); fl.cond.update()
im2 = {"cpu": convert(fl)}; im2["cuda"] = convert(fl).cuda(); im2["cuda"].cond = im2["cpu"].cond
rows, ok = [], True
with torch.no_grad():
    for stem in stems:
        m = meta[stem]; black, white = float(m["black"]), float(m["white"])
        P = torch.from_numpy(np.load(os.path.join(DATA, m["crops"][0])).astype(np.float64)[:, :T, :T])[None]
        x = ((P - black) / (white - black)).clamp(0, 1)
        tp, (h, w) = pad32(x.float())
        nb_f, _ = code_tile(l1f, "msh", comp.fwd(tp.cuda()))                       # float L1 bytes, same tile
        for snd, rcv in (("cuda", "cpu"), ("cpu", "cuda")):
            e1 = im1[snd].compress(tp.to(snd))
            XH_s = im1[snd].decompress(e1["strings"], e1["shape"], black, white)[..., :h, :w]
            XH_r = im1[rcv].decompress(e1["strings"], e1["shape"], black, white)[..., :h, :w]
            r = dict(file=stem, sender=snd, l1_equal=bool(torch.equal(XH_s.cpu(), XH_r.cpu())),
                     l1_bytes=sum(len(s[0]) for s in e1["strings"]) + 4, l1_bytes_float=nb_f, k={})
            for k in KS:
                Ps = P.to(snd); d, wd, _ = side_inputs(m, k, Ps, XH_s)
                xh, aux = im2[snd].inputs(XH_s, black, white, m["noise"], wd)
                s2 = im2[snd].compress(xh, aux, k, d)
                # receiver: only the streams, the side information (noise fit, black, white) and the shared model
                Pr = P.to(rcv); _, wd_r, qh_r = side_inputs(m, k, Pr, XH_r)       # P is used here ONLY to get the shapes/wd at XH_r
                xh_r, aux_r = im2[rcv].inputs(XH_r, black, white, m["noise"], wd_r)
                dd = im2[rcv].decompress(s2, xh_r, aux_r, k)
                viol = 0
                for p in range(4):
                    st, rp = bins_starts(k, m["noise"][p]["a"], m["noise"][p]["b"], m["black"], int(m["white"]))
                    rec = torch.from_numpy(rp.astype(np.float64)).to(rcv)[(qh_r[0, p] + dd[0, p].long())]
                    sig = torch.sqrt(m["noise"][p]["a"] * (Pr[0, p] - black).clamp_min(0) + m["noise"][p]["b"])
                    viol += int(((rec - Pr[0, p]).abs() > k * sig + 1e-6).sum())
                r["k"][str(k)] = dict(wrong=int((dd.cpu() != d.cpu()).sum()), violations=viol, l2_bytes=sum(len(x_) for x_ in s2))
                ok &= r["l1_equal"] and viol == 0 and r["k"][str(k)]["wrong"] == 0
            rows.append(r); print(r, flush=True)
mx, exact = acc_ok(); ok &= exact
out = dict(n_files=N, tile=T, fa=FA, max_sum=mx, sums_below_2p53=exact, rows=rows, all_ok=bool(ok), torch=torch.__version__, cuda=torch.version.cuda,
           l1_int_over_float_pct=100 * (sum(r["l1_bytes"] for r in rows) / sum(r["l1_bytes_float"] for r in rows) - 1),
           produced_by="tools/test_intnet_chain.py")
json.dump(out, open("evidence/intnet_chain_test.json", "w"), indent=1)
print(("PASS" if ok else "FAIL") + f": FA {FA}, largest sum {mx:.3g} (2^53 = 9.0e15); {len(rows)} sender/receiver pairs; integer L1 bytes {out['l1_int_over_float_pct']:+.2f} % vs float")
