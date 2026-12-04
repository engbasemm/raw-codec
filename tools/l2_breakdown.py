"""Where the learned L2 spends its bits: real rANS bytes per plane (G1, G2, R, B) and per pass (phases 1-4) on the validation
crops, for one L2 checkpoint, at every k. Diagnostic for design choices (validation split only). Also: the fraction of zero
residuals per pass, and the order-0 empirical entropy of d per pass (what a coder without any context would need).
CPU only (the GPU is reserved for training): byte counts may differ from a GPU run by a few bytes per file; totals are not
reported as results, only the split.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 10 python -m tools.l2_breakdown --l2 runs/<l2>/last.pth \
        --data <packed> --l1-eval runs/<l1>/eval_val --out runs/<l2>/breakdown_val.json
"""
import argparse, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rawcodec.l2 import ARCHS, ORDER, PHASES  # noqa: E402
from rawcodec.train_l2 import KS, Tables, residuals  # noqa: E402

PN = {0: "R", 1: "G1", 2: "G2", 3: "B"}


def h0(v):
    _, c = np.unique(v, return_counts=True); p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2", required=True); ap.add_argument("--data", required=True); ap.add_argument("--l1-eval", required=True)
    ap.add_argument("--out", required=True)
    g = ap.parse_args()
    torch.set_num_threads(4)
    ck = torch.load(g.l2, map_location="cpu", weights_only=False); a = ck["args"]
    assert a.get("arch") == "spatial", "breakdown by pass needs the spatial L2"
    l2 = ARCHS["spatial"](a["channels"], a["blocks"])
    l2.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith("cond.")}, strict=False)
    l2.eval(); l2.cond.update()
    meta = json.load(open(os.path.join(g.data, "meta.json")))
    l1 = json.load(open(os.path.join(g.l1_eval, "l1.json")))
    stems = sorted(l1["files"]); tab = Tables([meta[s] for s in stems], "cpu")
    acc = {k: np.zeros((4, 4)) for k in KS}; npix = {k: np.zeros((4, 4)) for k in KS}
    zero = {k: np.zeros((4, 4)) for k in KS}; ent = {k: np.zeros((4, 4)) for k in KS}
    for fid, stem in enumerate(stems):
        m = meta[stem]
        P = torch.from_numpy(np.load(os.path.join(g.data, m["crops"][0])).astype(np.float32))[None]
        black, white = m["black"], float(m["white"])
        XH = torch.from_numpy(np.load(os.path.join(g.l1_eval, f"{stem}_l1.npy")).astype(np.float32))[None]
        xh_n = (XH - black) / (white - black)
        for k in KS:
            ks = torch.tensor([k]); d, logw, _ = residuals(tab, P, XH, [fid], ks)
            s = l2.compress(xh_n, logw, ks, d)
            for i, p in enumerate(ORDER):
                for st in range(4):
                    a_, b_ = PHASES[st]; v = d[0, p, a_::2, b_::2].numpy().ravel()
                    acc[k][i, st] += 8 * len(s[4 * i + st]); npix[k][i, st] += v.size
                    zero[k][i, st] += (v == 0).sum(); ent[k][i, st] += h0(v) * v.size
        print(stem, flush=True)
    out = {}
    for k in KS:
        out[f"k{k}"] = dict(bits_per_pixel=(acc[k] / npix[k]).tolist(), zero_frac=(zero[k] / npix[k]).tolist(),
                            h0=(ent[k] / npix[k]).tolist(), share=(acc[k] / acc[k].sum()).tolist())
    json.dump(dict(l2=g.l2, files=len(stems), planes=[PN[p] for p in ORDER], passes=[1, 2, 3, 4], res=out),
              open(g.out, "w"), indent=1)
    for k in KS:
        r = out[f"k{k}"]
        print(f"\nk={k}: bits per pixel of each pass (rows planes {[PN[p] for p in ORDER]}, cols passes 1-4) | order-0 H | zeros")
        for i in range(4):
            print(f"  {PN[ORDER[i]]:>2} " + " ".join(f"{x:5.2f}" for x in r["bits_per_pixel"][i]) + " | "
                  + " ".join(f"{x:5.2f}" for x in r["h0"][i]) + " | " + " ".join(f"{x:4.2f}" for x in r["zero_frac"][i]))


if __name__ == "__main__":
    main()
