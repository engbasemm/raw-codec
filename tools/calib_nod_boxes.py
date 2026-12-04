"""Measures the mapping from NOD's 3936 x 2624 annotation frame to the D750 NEF's sensor grid (3968 x 2640), u = sx x + ox,
v = sy y + oy, by registering each NEF's RAW against the camera JPEG embedded in the same NEF (3936 x 2624, the annotation frame).
Same method and output format as tools/calib_pascal_boxes.py (whose register() is reused); nothing about the geometry is assumed.

The JPEG is box-averaged by D (default 4) to keep the registration fast; the mapping is found in that frame and converted to the
full frame (sx_full = sx / D; offsets unchanged, since the reference's continuous coordinate is D times the reduced one).
Geometric candidate: sx = sy = 1, centred crop ox = (3968 - 3936) / 2 = 16, oy = (2640 - 2624) / 2 = 8.

    python tools/calib_nod_boxes.py --index <nod index.json> --out <calib.json> [--n 30]
"""
import argparse, io, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
from calib_pascal_boxes import green_sensor, register, to_ref  # noqa: E402
from rawdet.pascal import read_planes  # noqa: E402

W, H = 3936, 2624


def thumb(nef, D):
    import rawpy
    from PIL import Image
    with rawpy.imread(nef) as r:
        t = r.extract_thumb()
    im = np.asarray(Image.open(io.BytesIO(t.data)).convert("L"), np.float64)
    assert im.shape == (H, W), im.shape
    return im[: H // D * D, : W // D * D].reshape(H // D, D, W // D, D).mean((1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=30); ap.add_argument("--D", type=int, default=4)
    ap.add_argument("--max-spread", type=float, default=2.0)
    ap.add_argument("--split", default="train", choices=("train", "val"))     # never test
    g = ap.parse_args(); D = g.D
    idx = json.load(open(g.index))
    stems = [s for s, e in sorted(idx.items()) if e["split"] == g.split]
    stems = [stems[i] for i in np.random.default_rng(0).choice(len(stems), min(g.n, len(stems)), replace=False)]
    x0 = np.array([D, D, 16.0, 8.0])
    rows = []
    for s in stems:
        P, off, _, _ = read_planes(idx[s]["nef"]); G, off = green_sensor(P, off)
        ref = to_ref(thumb(idx[s]["nef"], D))
        p, sc = register(G, off, ref, x0=x0, starts=(-8, 0, 8))
        rows.append(dict(stem=s, sx=p[0] / D, sy=p[1] / D, ox=p[2], oy=p[3], score=sc)); print(rows[-1], flush=True)
    A = np.array([[r["sx"], r["sy"], r["ox"], r["oy"]] for r in rows]); med = np.median(A, 0)
    corner = (np.abs((A[:, 0] - med[0]) * W + (A[:, 2] - med[2])).max(), np.abs((A[:, 1] - med[1]) * H + (A[:, 3] - med[3])).max())
    out = dict(sx=med[0], sy=med[1], ox=med[2], oy=med[3], n=len(rows), D=D, spread_px=list(map(float, corner)), images=rows,
               split=g.split, produced_by="tools/calib_nod_boxes.py")
    json.dump(out, open(g.out, "w"), indent=1)
    print(f"median sx {med[0]:.5f} sy {med[1]:.5f} ox {med[2]:.2f} oy {med[3]:.2f}; spread (sensor px) {corner}")
    if max(corner) > g.max_spread:
        print("SPREAD TOO LARGE: inspect before using the mapping"); sys.exit(1)


if __name__ == "__main__":
    main()
