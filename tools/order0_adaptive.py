"""Supervisor review v1.2, N3: the order-0 entropy of the L2 residual in tools/l2_breakdown.py is an oracle (it pays nothing for its
histogram). This adds the code length of an adaptive order-0 coder that learns the histogram as it codes and pays for it: the
Krichevsky-Trofimov estimator over the alphabet [min, max] of each (file, plane, pass), plus 32 bits for min and max. Its ideal
code length is independent of the coding order and is achieved by an adaptive arithmetic coder within a few bytes. Same
residuals as the breakdown (L1 = runs/l1_lin_l0.05_s0 eval_val, val crops, every k). CPU, no network.

    python tools/order0_adaptive.py --data <packed> --l1-eval runs/l1_lin_l0.05_s0/eval_val --out evidence/order0_adaptive_val.json
"""
import argparse, json, os, sys

import numpy as np
import torch
from scipy.special import gammaln

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rawcodec.l2 import ORDER, PHASES  # noqa: E402
from rawcodec.train_l2 import KS, Tables, residuals  # noqa: E402


def kt_bits(v):
    lo, hi = int(v.min()), int(v.max()); A = hi - lo + 1
    c = np.bincount(v - lo, minlength=A).astype(np.float64); n = c.sum()
    nats = gammaln(n + A / 2) - gammaln(A / 2) - (gammaln(c + 0.5) - gammaln(0.5)).sum()
    return nats / np.log(2) + 32


def h0_bits(v):
    _, c = np.unique(v, return_counts=True); p = c / c.sum()
    return float(-(c * np.log2(p)).sum())


ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--l1-eval", required=True); ap.add_argument("--out", required=True)
g = ap.parse_args()
torch.set_num_threads(4)
meta = json.load(open(os.path.join(g.data, "meta.json"))); l1 = json.load(open(os.path.join(g.l1_eval, "l1.json")))
stems = sorted(l1["files"]); tab = Tables([meta[s] for s in stems], "cpu")
acc = {k: dict(h0=np.zeros((4, 4)), kt=np.zeros((4, 4)), n=np.zeros((4, 4))) for k in KS}
with torch.no_grad():
    for fid, stem in enumerate(stems):
        m = meta[stem]
        P = torch.from_numpy(np.load(os.path.join(g.data, m["crops"][0])).astype(np.float32))[None]
        XH = torch.from_numpy(np.load(os.path.join(g.l1_eval, f"{stem}_l1.npy")).astype(np.float32))[None]
        for k in KS:
            d, _, _ = residuals(tab, P, XH, [fid], torch.tensor([k]))
            for i, p in enumerate(ORDER):
                for st in range(4):
                    a_, b_ = PHASES[st]; v = d[0, p, a_::2, b_::2].numpy().ravel().astype(np.int64)
                    acc[k]["h0"][i, st] += h0_bits(v); acc[k]["kt"][i, st] += kt_bits(v); acc[k]["n"][i, st] += v.size
out = {f"k{k}": dict(h0=(a["h0"] / a["n"]).tolist(), adaptive=(a["kt"] / a["n"]).tolist(),
                     h0_all=float(a["h0"].sum() / a["n"].sum()), adaptive_all=float(a["kt"].sum() / a["n"].sum())) for k, a in acc.items()}
json.dump(dict(l1_eval=g.l1_eval, files=len(stems), planes_order=[int(p) for p in ORDER], res=out,
               produced_by="tools/order0_adaptive.py"), open(g.out, "w"), indent=1)
for k in KS:
    r = out[f"k{k}"]; print(f"k={k}: oracle h0 {r['h0_all']:.3f}  adaptive {r['adaptive_all']:.3f}  G1 pass 1/4 oracle "
                            f"{r['h0'][0][0]:.2f}/{r['h0'][0][3]:.2f} adaptive {r['adaptive'][0][0]:.2f}/{r['adaptive'][0][3]:.2f}")
