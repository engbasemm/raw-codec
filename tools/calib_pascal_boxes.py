"""Measures the mapping from PASCAL RAW's 600 x 400 annotation frame to the NEF's visible sensor grid, u = sx x + ox, v = sy y + oy,
by registering each NEF against its 600 x 400 image (PASCALRAW/jpg). The boxes of rawdet.pascal are mapped with the result;
nothing about the geometry is assumed.

Per image: the green planes (linear) are box-filtered and sampled at the sensor position of every 600 x 400 pixel centre under a
candidate mapping; the score is the normalised cross-correlation of the gradient magnitudes of log images (robust to the camera's
tone curve and colour processing). Nelder-Mead from the geometric candidate (sx = 6016/600, sy = 4000/400, ox = 9, oy = 6).
Output JSON: the median mapping over the images, the per-image values and their spread; the build refuses a spread above
--max-spread sensor pixels (then the mapping is not one global transform and must be inspected).

    python tools/calib_pascal_boxes.py --index <index.json> --jpg <PASCALRAW/jpg> --out <calib.json> [--n 30]
    python tools/calib_pascal_boxes.py --selftest <a D3200 NEF>     (synthetic check: a known mapping is recovered)
"""
import argparse, json, os, sys

import numpy as np
from scipy import ndimage, optimize

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from rawdet.pascal import read_planes  # noqa: E402

X0 = np.array([6016 / 600, 4000 / 400, 9.0, 6.0])          # sx, sy, ox, oy: geometric candidate


def green_sensor(P, off):
    """Linear green at the packed grid, box-filtered over ~10 sensor pixels; returns (image, offset)."""
    g = (P[1].astype(np.float64) + P[2]) / 2
    return ndimage.uniform_filter(g, 5), off


def feat(img):
    l = np.log(np.maximum(img, 1e-3))
    gy, gx = np.gradient(l)
    f = np.hypot(gx, gy)
    return (f - f.mean()) / (f.std() + 1e-9)


def sample(G, off, p, shape):
    sx, sy, ox, oy = p
    y, x = np.mgrid[0:shape[0], 0:shape[1]] + 0.5
    u, v = sx * x + ox, sy * y + oy                                  # sensor coordinates
    return ndimage.map_coordinates(G, [(v - off[0]) / 2 - 0.5, (u - off[1]) / 2 - 0.5], order=1, mode="nearest")


def register(G, off, ref, x0=X0, starts=(-6, 0, 6)):
    fr = feat(ref)
    cost = lambda p: -float((feat(sample(G, off, p, ref.shape)) * fr).mean())
    best = None
    for dx in starts:                                               # a few starts: the offsets are not known to a pixel
        for dy in starts:
            r = optimize.minimize(cost, np.asarray(x0, float) + [0, 0, dx, dy], method="Nelder-Mead",
                                  options=dict(xatol=0.02, fatol=1e-5, maxiter=600, initial_simplex=None))
            if best is None or r.fun < best.fun:
                best = r
    return best.x, -best.fun


def to_ref(rgb_or_gray):
    a = np.asarray(rgb_or_gray, np.float64)
    if a.ndim == 3:
        a = a[..., :3].mean(2)
    return (a / 255.0) ** 2.2 + 1e-3                              # undo the display gamma roughly (scores use log gradients)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index"); ap.add_argument("--jpg"); ap.add_argument("--out"); ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--ext", default=".jpg")                         # the 600 x 400 PNGs of data/PASCAL_RAW/png work too
    ap.add_argument("--max-spread", type=float, default=2.0); ap.add_argument("--selftest")
    g = ap.parse_args()
    if g.selftest:
        P, off, _, _ = read_planes(g.selftest)
        G, off = green_sensor(P, off)
        truth = np.array([10.027, 10.0, 8.0, 5.0])
        ref = sample(G, off, truth, (400, 600)) ** (1 / 2.2)         # a display-like 600 x 400 image under a known mapping
        ref = to_ref(np.clip(ref / ref.max() * 255, 0, 255))
        p, s = register(G, off, ref)
        err = np.abs(p - truth); print(f"selftest: truth {truth}, found {np.round(p, 3)}, score {s:.3f}, |err| {np.round(err, 3)}")
        ok = err[0] < 0.01 and err[1] < 0.01 and err[2] < 1.5 and err[3] < 1.5
        print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
    from PIL import Image
    idx = json.load(open(g.index))
    stems = [s for s, e in sorted(idx.items()) if e["split"] == "train"]
    stems = [stems[i] for i in np.random.default_rng(0).choice(len(stems), min(g.n, len(stems)), replace=False)]
    rows = []
    for s in stems:
        P, off, _, _ = read_planes(idx[s]["nef"]); G, off = green_sensor(P, off)
        ref = to_ref(Image.open(os.path.join(g.jpg, s + g.ext)))
        p, sc = register(G, off, ref)
        rows.append(dict(stem=s, sx=p[0], sy=p[1], ox=p[2], oy=p[3], score=sc)); print(rows[-1], flush=True)
    A = np.array([[r["sx"], r["sy"], r["ox"], r["oy"]] for r in rows]); med = np.median(A, 0)
    # spread in sensor pixels at the far corner of the frame
    corner = np.abs((A[:, 0] - med[0]) * 600 + (A[:, 2] - med[2])).max(), np.abs((A[:, 1] - med[1]) * 400 + (A[:, 3] - med[3])).max()
    out = dict(sx=med[0], sy=med[1], ox=med[2], oy=med[3], n=len(rows), spread_px=list(map(float, corner)), images=rows,
               produced_by="tools/calib_pascal_boxes.py")
    json.dump(out, open(g.out, "w"), indent=1)
    print(f"median sx {med[0]:.4f} sy {med[1]:.4f} ox {med[2]:.2f} oy {med[3]:.2f}; spread (sensor px) {corner}")
    if max(corner) > g.max_spread:
        print("SPREAD TOO LARGE: inspect before using the mapping"); sys.exit(1)


if __name__ == "__main__":
    main()
