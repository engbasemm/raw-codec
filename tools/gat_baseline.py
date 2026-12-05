"""Classical noise-bound baselines on the validation crops (supervisor review, 4 Dec 2026, S3; development only, CPU only).

Same crops, same bound |x_hat - x| <= k sigma(x), sigma(x) = sqrt(a max(x - black, 0) + b) (each plane's own fit), same rate unit
(bits per sensor pixel of real bitstreams, 64 bytes of side information), every pixel checked (asserted).

  jls_const  JPEG-LS near-lossless on the RAW planes with one constant NEAR = floor(k * min sigma) per file (exact guarantee;
             k = 0: JPEG-LS lossless).
  jls_vst    JPEG-LS near-lossless after a variance-stabilising transform (the classical noise-bound coder). Per plane,
             f(x) = 2 sqrt(a (x - black) + b) / a for x >= black and its tangent line below black (f' = 1/sigma everywhere, so
             one unit of f is one sigma); g = round(S f) + offset, S = 16 (lowered per file if g would exceed 16 bits), planes
             tiled into one image; JPEG-LS with NEAR = N;
             the decoder inverts f and rounds to the nearest code. N is the largest value whose reconstruction meets the bound
             on every pixel of the file (searched down from floor(k S); the encoder checks, the decoder needs only N).
  floor      the paper's floor (noise-shaped indices + JPEG XL), copied from eval_l2 for the same crops.
  jls_idx    JPEG-LS lossless on the same noise-shaped indices as the floor (same quantiser, other entropy coder).
  jxl_vst    JPEG XL lossless after the same VST, uniformly quantised with step 2N+1 (N the largest value meeting the bound on
             every pixel; same transform as jls_vst, other entropy coder). With these, floor vs jls_idx isolates the entropy coder
             at the floor's quantiser, and floor vs jxl_vst the quantiser at JPEG XL (supervisor review v1.2, N8).

    OMP_NUM_THREADS=4 nice -n 15 ~/venvs/paper2/bin/python -I tools/gat_baseline.py --data <packed> \
        --l1-eval runs/l1_lin_l0.05_s0/eval_val --floor runs/l1_lin_l0.05_s0/eval_val/l2_summary.json --out evidence/gat_baseline_val.json
"""
import argparse, json, os, sys

import imagecodecs as ic
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floor_check import bins, tile  # noqa: E402

KS = (0.0, 0.25, 0.5, 1.0)
SIDE_BYTES = 64
S = 16


def jls_bits(img, near):
    a = img.astype(np.uint16)
    s = ic.jpegls_encode(a, level=near if near > 0 else None)
    d = np.asarray(ic.jpegls_decode(s)).reshape(a.shape).astype(np.int64)
    assert np.abs(d - a).max() <= near
    return 8 * len(s), d


def vst(a, b, black):
    sb = np.sqrt(b)
    def f(x):
        x = np.asarray(x, np.float64)
        return np.where(x >= black, 2 * np.sqrt(a * np.maximum(x - black, 0) + b) / a, 2 * sb / a + (x - black) / sb)
    def finv(y):
        y = np.asarray(y, np.float64); y0 = 2 * sb / a
        return np.where(y >= y0, ((a * y / 2) ** 2 - b) / a + black, black + (y - y0) * sb)
    return f, finv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--l1-eval", required=True); ap.add_argument("--floor", required=True)
    ap.add_argument("--out", required=True)
    g = ap.parse_args()
    meta = json.load(open(os.path.join(g.data, "meta.json")))
    stems = sorted(json.load(open(os.path.join(g.l1_eval, "l1.json")))["files"])
    floor = {r["file"]: r["res"] for r in json.load(open(g.floor))["rows"]}
    rows = []
    for stem in stems:
        m = meta[stem]; X = np.load(os.path.join(g.data, m["crops"][0])).astype(np.int64)
        black, white = float(m["black"]), max(int(m["white"]), int(X.max())); n = X[0].size * 4
        ab = [(m["noise"][p]["a"], m["noise"][p]["b"]) for p in range(4)]
        sig = [np.sqrt(a * np.maximum(X[p] - black, 0) + b) for p, (a, b) in enumerate(ab)]
        row = dict(file=stem, density=m["density"], res={})
        for k in KS:
            r = dict(floor_bpp=floor[stem][f"k{k}"]["floor_bpp"])
            # JPEG-LS, constant NEAR
            near = int(np.floor(k * min(np.sqrt(b) for _, b in ab))) if k > 0 else 0
            bits, d = jls_bits(tile([X[p] for p in range(4)]), near)
            h, w = X[0].shape; rec = [d[:h, :w], d[:h, w:], d[h:, :w], d[h:, w:]]
            assert all((np.abs(rec[p] - X[p]) <= k * sig[p] + 1e-9).all() for p in range(4))
            r["jls_const_bpp"] = (bits + 8 * SIDE_BYTES) / n; r["jls_const_near"] = near
            # JPEG-LS after the VST
            if k == 0:
                r["jls_vst_bpp"] = r["jls_const_bpp"]; r["jls_vst_near"] = 0
            else:
                span = max(vst(a, b, black)[0](white) - vst(a, b, black)[0](0) for a, b in ab)
                Sf = min(S, int(65000 // (span + 2)))
                G, inv = [], []
                for p, (a, b) in enumerate(ab):
                    f, finv = vst(a, b, black); off = -int(np.floor(Sf * f(0))) + 1
                    G.append(np.round(Sf * f(X[p])).astype(np.int64) + off); inv.append((finv, off))
                img = tile(G); assert img.min() >= 0 and img.max() < 65536
                done = False
                for N in range(int(np.floor(k * Sf)), -1, -1):
                    bits, d = jls_bits(img, N)
                    dec = [d[:h, :w], d[:h, w:], d[h:, :w], d[h:, w:]]
                    ok = True
                    for p in range(4):
                        finv, off = inv[p]
                        xr = np.clip(np.round(finv((dec[p] - off) / Sf)), 0, white)
                        if not (np.abs(xr - X[p]) <= k * sig[p] + 1e-9).all():
                            ok = False; break
                    if ok:
                        r["jls_vst_bpp"] = (bits + 8 * SIDE_BYTES) / n; r["jls_vst_near"] = N; r["jls_vst_S"] = Sf; done = True; break
                assert done, (stem, k)
            # same noise-shaped indices as the floor, JPEG-LS lossless
            idx = []
            for p, (a, b) in enumerate(ab):
                lut = np.arange(white + 1) if k == 0 else bins(k, a, b, int(black), white)[0]
                idx.append(lut[X[p]])
            bits, _ = jls_bits(tile(idx), 0); r["jls_idx_bpp"] = (bits + 8 * SIDE_BYTES) / n
            # JPEG XL after the VST, uniform quantiser with step 2N+1
            if k == 0:
                s_ = ic.jpegxl_encode(tile([X[p] for p in range(4)]).astype(np.uint16), lossless=True, effort=7, numthreads=4)
                r["jxl_vst_bpp"] = (8 * len(s_) + 8 * SIDE_BYTES) / n; r["jxl_vst_N"] = 0
            else:
                done = False
                for N in range(int(np.floor(k * Sf)), -1, -1):
                    st = 2 * N + 1; Q = [np.floor((G[p] + N) / st).astype(np.int64) for p in range(4)]; ok = True
                    for p in range(4):
                        finv, off = inv[p]
                        xr = np.clip(np.round(finv((Q[p] * st - off) / Sf)), 0, white)
                        if not (np.abs(xr - X[p]) <= k * sig[p] + 1e-9).all():
                            ok = False; break
                    if ok:
                        img_q = tile(Q); s_ = ic.jpegxl_encode(img_q.astype(np.uint16), lossless=True, effort=7, numthreads=4)
                        assert np.array_equal(np.asarray(ic.jpegxl_decode(s_)).reshape(img_q.shape), img_q)
                        r["jxl_vst_bpp"] = (8 * len(s_) + 8 * SIDE_BYTES) / n; r["jxl_vst_N"] = N; done = True; break
                assert done, (stem, k, "jxl_vst")
            row["res"][f"k{k}"] = r
        rows.append(row)
        print(stem, {k: (round(v["floor_bpp"], 2), round(v["jls_const_bpp"], 2), round(v["jls_vst_bpp"], 2), v["jls_vst_near"])
                     for k, v in row["res"].items()}, flush=True)
    summ = {}
    for name, sel in (("all", rows), ("density>=0.5", [r for r in rows if r["density"] >= 0.5])):
        summ[name] = {"n": len(sel)}
        for k in KS:
            fl = np.mean([r["res"][f"k{k}"]["floor_bpp"] for r in sel])
            summ[name][f"k{k}"] = {c: dict(mean=float(np.mean([r["res"][f"k{k}"][c + "_bpp"] for r in sel])),
                                           saving_vs_floor_pct=float(100 * (1 - np.mean([r["res"][f"k{k}"][c + "_bpp"] for r in sel]) / fl)))
                                   for c in ("floor", "jls_const", "jls_vst", "jls_idx", "jxl_vst")}
    json.dump(dict(data=g.data, floor=g.floor, S=S, summary=summ, rows=rows), open(g.out, "w"), indent=1)
    for name, s in summ.items():
        print(f"\n{name} ({s['n']} files): mean bpp (saving vs floor)")
        for k in KS:
            print(f"  k={k:4.2f} " + "  ".join(f"{c} {v['mean']:.3f} ({v['saving_vs_floor_pct']:+.1f} %)" for c, v in s[f"k{k}"].items()))


if __name__ == "__main__":
    main()
