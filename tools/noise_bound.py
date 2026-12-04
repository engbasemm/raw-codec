"""Noise lower bound on the rate of ANY near-lossless coder of the noise-shaped indices (validation crops, development only).

Model: observed code y = round(mu + n), n ~ N(0, sigma(mu)^2), noise independent across pixels (the capture's own fit,
sigma^2 = a max(mu - black, 0) + b). Even a coder that knows the clean signal mu exactly must spend H(q_k(y) | mu) bits per
pixel on the index. We use mu ~ x (the observed code) as the proxy for the clean value; H depends on mu only through sigma(mu)
and the local bin layout, so the proxy changes little. The bound uses the real bins of rawcodec/bounds.py.
Caveats (reported with the numbers): (1) the bound is only as good as the noise fit (an over-estimated sigma raises it);
(2) files whose camera quantises the codes (low code density) occupy fewer codes than the model assumes, so for them the bound is
too high; they are reported separately; (3) real noise has some spatial correlation (demosaic-free RAW: small), ignored.

    python tools/noise_bound.py --data <packed> --floor runs/<l1>/eval_val/l2_summary.json --out evidence/noise_bound_val.json
"""
import argparse, json, os, sys

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rawcodec.bounds import bins_starts  # noqa: E402

KS = (0.0, 0.25, 0.5, 1.0)


def entropy_per_value(vals, k, a, b, black, white):
    """H(q_k(round(mu + n))) for every mu in vals (DN)."""
    starts, _ = bins_starts(k, a, b, black, white)
    edges_lo = starts.astype(np.float64) - 0.5
    edges_hi = np.append(starts[1:], white + 1).astype(np.float64) - 0.5
    edges_lo[0] = -np.inf; edges_hi[-1] = np.inf                    # clipping at 0 and white: mass falls in the end bins
    out = np.empty(len(vals))
    for i, mu in enumerate(vals):
        s = np.sqrt(a * max(mu - black, 0.0) + b)
        j0 = max(np.searchsorted(starts, mu - 8 * s - 2) - 1, 0); j1 = min(np.searchsorted(starts, mu + 8 * s + 2) + 1, len(starts))
        p = ndtr((edges_hi[j0:j1] - mu) / s) - ndtr((edges_lo[j0:j1] - mu) / s)
        p = p[p > 1e-15]; p = p / p.sum()
        out[i] = -(p * np.log2(p)).sum()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--floor", required=True); ap.add_argument("--out", required=True)
    g = ap.parse_args()
    meta = json.load(open(os.path.join(g.data, "meta.json")))
    floor = {r["file"]: r["res"] for r in json.load(open(g.floor))["rows"]}
    rows = []
    for stem in sorted(floor):
        m = meta[stem]; P = np.load(os.path.join(g.data, m["crops"][0])).astype(np.int64)
        black, white = m["black"], int(m["white"]); res = {}
        for k in KS:
            tot = 0.0
            for p in range(4):
                v, c = np.unique(P[p], return_counts=True)
                h = entropy_per_value(v.astype(np.float64), k, m["noise"][p]["a"], m["noise"][p]["b"], black, white)
                tot += float((h * c).sum())
            bound = tot / P.size
            res[f"k{k}"] = dict(bound_bpp=bound, floor_bpp=floor[stem][f"k{k}"]["floor_bpp"])
        rows.append(dict(file=stem, density=m["density"], res=res))
        print(stem, {k: round(v["bound_bpp"], 2) for k, v in res.items()}, flush=True)
    summ = {}
    for name, sel in (("all", rows), ("density>=0.5", [r for r in rows if r["density"] >= 0.5])):
        summ[name] = {"n": len(sel)}
        for k in KS:
            b = np.mean([r["res"][f"k{k}"]["bound_bpp"] for r in sel]); f = np.mean([r["res"][f"k{k}"]["floor_bpp"] for r in sel])
            summ[name][f"k{k}"] = dict(bound=b, floor=f, max_saving_pct=100 * (1 - b / f))
    json.dump(dict(data=g.data, floor=g.floor, summary=summ, rows=rows), open(g.out, "w"), indent=1)
    for name, s in summ.items():
        print(f"\n{name} ({s['n']} files): mean bound / floor / largest possible saving vs floor")
        for k in KS:
            r = s[f"k{k}"]; print(f"  k={k:4.2f}  {r['bound']:.3f}  {r['floor']:.3f}  {r['max_saving_pct']:+.1f} %")


if __name__ == "__main__":
    main()
