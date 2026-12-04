"""L2 evaluation with REAL bitstreams (runs in ~/venvs/paper2): the bounded residual layer on top of a decoded L1, and the floor on the
same files, so the two are compared on identical data.

For each k and each test file, with the file's noise model (per plane a, b; black; white) and floor_check.bins (guaranteed
|x - r| <= k sigma(x) for every x in a bin):
  floor : index planes q(x), tiled 2x2, JPEG XL lossless                                   (no L1)
  L1+L2 : index residual d = q(x) - q(x_l1), offset to non-negative, tiled, JPEG XL lossless (decoder: q = q(x_l1) + d, r = reps[q])
Both are decoded and checked: the fraction of pixels outside the bound must be exactly 0 (asserted). Side information (black, white,
2 noise parameters x 4 planes, k) is counted as 64 bytes per file. k = 0 is lossless (every bin is one code value).

    ~/venvs/paper2/bin/python -I tools/eval_l2.py --data <packed> --l1 runs/<run>/eval --out evidence/<name>
"""
import argparse, json, os, sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import imagecodecs as ic
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floor_check import bins, tile  # noqa: E402

KS = [0.0, 0.25, 0.5, 1.0]
SIDE_BYTES = 64


def jxl_bits(img):
    a = img.astype(np.uint16)
    s = ic.jpegxl_encode(a, lossless=True, effort=7, numthreads=4)
    assert np.array_equal(np.asarray(ic.jpegxl_decode(s)).reshape(a.shape), a)
    return 8 * len(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--l1", required=True); ap.add_argument("--out", required=True)
    g = ap.parse_args()
    meta = json.load(open(os.path.join(g.data, "meta.json")))
    l1 = json.load(open(os.path.join(g.l1, "l1.json")))
    rows = []
    for stem, r1 in sorted(l1["files"].items()):
        m = meta[stem]
        X = np.load(os.path.join(g.data, m["crops"][0])).astype(np.int64)
        XH = np.load(os.path.join(g.l1, f"{stem}_l1.npy")).astype(np.int64)
        white, black = max(int(m["white"]), int(X.max())), float(m["black"])
        XH = np.clip(XH, 0, white)                          # never clip the original: k = 0 must be exactly lossless
        n = X[0].size * 4
        row = dict(file=stem, density=m["density"], l1_bpp=r1["bpp"], res={})
        for k in KS:
            qs, ds = [], []
            for p in range(4):
                a, b = m["noise"][p]["a"], m["noise"][p]["b"]
                if k == 0:
                    lut, reps = np.arange(white + 1), np.arange(white + 1)
                else:
                    lut, reps = bins(k, a, b, black, white)
                q, qh = lut[X[p]], lut[XH[p]]
                d = q - qh
                rec = reps[qh + d]                          # decoder side
                sig = np.sqrt(a * np.maximum(X[p] - black, 0) + b)
                assert int((np.abs(rec - X[p]) > k * sig + 1e-9).sum()) == 0, (stem, k, p)
                qs.append(q); ds.append(d)
            D = tile(ds); off = int(-D.min())
            assert D.max() + off < 65536
            floor = (jxl_bits(tile(qs)) + 8 * SIDE_BYTES) / n
            l2 = (jxl_bits(D + off) + 8 * SIDE_BYTES + 16) / n
            row["res"][f"k{k}"] = dict(floor_bpp=floor, l2_bpp=l2, total_bpp=r1["bpp"] + l2)
        rows.append(row)
        print(stem, {k: (round(v["floor_bpp"], 3), round(v["total_bpp"], 3)) for k, v in row["res"].items()}, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(g.out)), exist_ok=True)
    json.dump(dict(l1=g.l1, ckpt=l1["ckpt"], rows=rows), open(g.out + ".json", "w"), indent=1)
    L = [f"# produced by tools/eval_l2.py: {len(rows)} files of the evaluated split (see the L1 eval folder), L1 from {l1['ckpt']}; bits per sensor pixel, real bitstreams,",
         "# every pixel checked within k*sigma(x) (0 outside, asserted). floor = noise-bounded indices + JPEG XL lossless (no L1)",
         f"L1 alone: mean {np.mean([r['l1_bpp'] for r in rows]):.3f} bpp"]
    for k in KS:
        f = np.array([r["res"][f"k{k}"]["floor_bpp"] for r in rows]); t = np.array([r["res"][f"k{k}"]["total_bpp"] for r in rows])
        L.append(f"k {k:4.2f}  floor mean {f.mean():.3f}  L1+L2 mean {t.mean():.3f}  (L1+L2 < floor in {int((t < f).sum())}/{len(rows)} files)")
    open(g.out + ".txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
