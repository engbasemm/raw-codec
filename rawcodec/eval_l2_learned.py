"""Real-bitstream evaluation of the learned L2 layer, on the decoded L1 files written by eval_l1 (same files, same L1 bytes).

Per file and k: d = q_k(x) - q_k(x_l1) is coded plane by plane (rANS; tiles of --tile, independent on both sides), decoded, checked
equal to d, and the RAW is rebuilt as reps[q_k(x_l1) + d]; every pixel is checked within k sigma(x) (asserted; k = 0 exact).
Total = L1 bytes (eval_l1) + L2 bytes + 64 bytes of side information. The floor (noise-bounded indices + JPEG XL lossless, no L1)
for the same files is read from eval_l2.py's summary when given (--floor), so the two are compared on identical data.

    python -m rawcodec.eval_l2_learned --l2 runs/<l2>/last.pth --data <packed> --l1-eval runs/<l1>/eval_val \
        --floor runs/<l1>/eval_val/l2_summary.json --out runs/<l2>/eval_val
"""
import argparse, json, os

import numpy as np
import torch

from .l2f import ARCHS, sigma_feature
from .train_l2 import KS, Tables, residuals

SIDE_BYTES = 64


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2", required=True); ap.add_argument("--data", required=True); ap.add_argument("--l1-eval", required=True)
    ap.add_argument("--floor", default=None); ap.add_argument("--out", required=True); ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--max-files", type=int, default=0)      # smoke tests only
    g = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(g.l2, map_location="cpu"); a = ck["args"]
    l2 = ARCHS[a.get("arch", "plane")](a["channels"], a["blocks"]); no_l1 = a.get("no_l1", False)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    l2.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith("cond.")}, strict=False)
    l2.to(dev).eval(); l2.cond.update()                  # tables rebuilt from the fixed scale list (deterministic)
    meta = json.load(open(os.path.join(g.data, "meta.json")))
    l1 = json.load(open(os.path.join(g.l1_eval, "l1.json")))
    floor = {}
    if g.floor and os.path.exists(g.floor):
        floor = {r["file"]: r["res"] for r in json.load(open(g.floor))["rows"]}
    stems = sorted(l1["files"])[: g.max_files or None]; tab = Tables([meta[s] for s in stems], dev)
    os.makedirs(g.out, exist_ok=True); rows = []
    for fid, stem in enumerate(stems):
        m = meta[stem]
        P = torch.from_numpy(np.load(os.path.join(g.data, m["crops"][0])).astype(np.float32))[None].to(dev)
        black, white = m["black"], float(m["white"])
        if no_l1:                                             # control: no L1 bytes, black level everywhere, zero L1 input
            XH = torch.full_like(P, float(black)); xh_n = torch.zeros_like(P)
        else:
            XH = torch.from_numpy(np.load(os.path.join(g.l1_eval, f"{stem}_l1.npy")).astype(np.float32))[None].to(dev)
            xh_n = (XH - black) / (white - black)
        n = P[0, 0].numel() * 4
        row = dict(file=stem, density=m["density"], l1_bpp=0.0 if no_l1 else l1["files"][stem]["bpp"], res={})
        for k in KS:
            ks = torch.tensor([k])
            d, logw, qh = residuals(tab, P, XH, [fid], ks)
            if getattr(l2, "needs_sigma", False):
                logw = torch.cat([logw, sigma_feature(tab, XH, [fid], logw)], 1)
            nbytes = SIDE_BYTES
            H, W = P.shape[-2:]
            dec = torch.zeros_like(d)
            for y0 in range(0, H, g.tile):
                for x0 in range(0, W, g.tile):
                    sl = (Ellipsis, slice(y0, y0 + g.tile), slice(x0, x0 + g.tile))
                    s = l2.compress(xh_n[sl], logw[sl], ks.to(dev), d[sl])
                    nbytes += sum(len(x) for x in s) + 8
                    dec[sl] = l2.decompress(s, xh_n[sl], logw[sl], ks.to(dev))
            assert torch.equal(dec, d), (stem, k)
            for p in range(4):                                    # rebuild and check the bound on every pixel
                _, _, reps = tab.get(fid, p, k)
                rec = reps[qh[0, p] + dec[0, p].long()].float()
                a_, b_ = m["noise"][p]["a"], m["noise"][p]["b"]
                sig = torch.sqrt(a_ * (P[0, p] - black).clamp_min(0) + b_)
                assert int(((rec - P[0, p]).abs() > k * sig + 1e-6).sum()) == 0, (stem, k, p)
            l2bpp = 8 * nbytes / n
            r = dict(l2_bpp=l2bpp, total_bpp=row["l1_bpp"] + l2bpp)
            if stem in floor:
                r["floor_bpp"] = floor[stem][f"k{k}"]["floor_bpp"]; r["l2_jxl_total_bpp"] = floor[stem][f"k{k}"]["total_bpp"]
            row["res"][f"k{k}"] = r
        rows.append(row)
        print(stem, {k: round(v["total_bpp"], 3) for k, v in row["res"].items()}, flush=True)
    json.dump(dict(l2=g.l2, l1_eval=g.l1_eval, rows=rows), open(os.path.join(g.out, "l2_learned.json"), "w"), indent=1)
    L = [f"# produced by rawcodec/eval_l2_learned.py: {len(rows)} files, L2 {g.l2}, L1 from {'none (--no-l1 control)' if no_l1 else l1['ckpt']}; bits per sensor pixel,",
         "# real bitstreams, decoded and checked; every pixel within k*sigma(x) (asserted). floor = indices + JPEG XL (eval_l2.py)",
         f"L1 alone: mean {np.mean([r['l1_bpp'] for r in rows]):.3f}"]
    for k in KS:
        t = np.array([r["res"][f"k{k}"]["total_bpp"] for r in rows])
        line = f"k {k:4.2f}  L1+learned L2 mean {t.mean():.3f}"
        if all("floor_bpp" in r["res"][f"k{k}"] for r in rows):
            f = np.array([r["res"][f"k{k}"]["floor_bpp"] for r in rows])
            line += f"  floor mean {f.mean():.3f}  saving vs floor {100 * (1 - t.mean() / f.mean()):+.1f} %  (below floor in {(t < f).sum()}/{len(rows)})"
        L.append(line)
    open(os.path.join(g.out, "l2_learned.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
