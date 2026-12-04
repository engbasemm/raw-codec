"""Where is NOD's 3936 x 2624 annotation frame inside the 3968 x 2640 sensor grid? Measured from content, not assumed.

Facts (4 Dec 2026): NOD's rawpy JPEGs (Nikon_rawpy.zip) are 3968 x 2640, rendered from the NEF by rawpy (same grid as the sensor);
the 'raw_new' and 'rawpy_new' boxes are identical, and every box is clipped to 3936 x 2624. The camera JPEG embedded in the NEF is
NOT the reference (tools/calib_nod_boxes.py: scale 0.97-0.99 and offsets varying per image, i.e. in-camera lens correction).

Method: tight boxes hug object outlines, so in the right frame the image gradient is high ON the box edges compared with a few
pixels away. For each candidate mapping u = x + ox, v = y + oy (and two scales) the score is the mean over boxes of
[gradient on the 4 edges] / [gradient 6-12 px inside and outside], on the rawpy JPEGs (log luminance). Output: the score map,
the best mapping and its margin over the runner-up. Val images only.

    python tools/calib_nod_edges.py --jpg-dir <dir of rawpy JPGs> --ann <raw_new_Nikon750_val.json> --out <json>
"""
import argparse, glob, json, os

import numpy as np
from PIL import Image
from scipy import ndimage


def edge_score(G, boxes, ox, oy, s=1.0):
    H, W = G.shape; vals = []
    for x, y, w, h in boxes:
        if w < 40 or h < 40:
            continue
        x0, y0, x1, y1 = (s * x + ox, s * y + oy, s * (x + w) + ox, s * (y + h) + oy)
        on, off = [], []
        for d, lst in ((0, on), (-9, off), (9, off)):
            # left/right edges move outward with d>0? use: d>0 = outside for right/bottom, inside for left/top; average both sides
            xs = np.clip(np.round([x0 + d, x1 - d]).astype(int), 0, W - 1); ys = np.clip(np.round([y0 + d, y1 - d]).astype(int), 0, H - 1)
            yy = np.arange(int(max(y0, 0)), int(min(y1, H)))
            xx = np.arange(int(max(x0, 0)), int(min(x1, W)))
            if len(yy) < 10 or len(xx) < 10:
                continue
            lst.append(np.concatenate([G[yy, xs[0]], G[yy, xs[1]], G[ys[0], xx], G[ys[1], xx]]).mean())
        if len(on) == 1 and len(off) == 2:
            vals.append(on[0] / (np.mean(off) + 1e-6))
    return float(np.mean(vals)) if vals else float("nan"), len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jpg-dir", required=True); ap.add_argument("--ann", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--range", type=int, default=40)
    g = ap.parse_args()
    d = json.load(open(g.ann))
    boxes = {}
    for a in d["annotations"]:
        boxes.setdefault(a["image_id"], []).append(a["bbox"])
    imgs = []
    for f in sorted(glob.glob(os.path.join(g.jpg_dir, "*.JPG"))):
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem not in boxes:
            continue
        L = np.asarray(Image.open(f).convert("L"), np.float64)
        G = ndimage.gaussian_gradient_magnitude(np.log(L + 2), 1.5)
        imgs.append((stem, G, boxes[stem]))
    R = g.range
    cands = [(ox, oy, s) for s in (1.0,) for ox in range(-4, 2 * R + 1, 2) for oy in range(-4, R + 1, 2)]
    cands += [(16, 8, 1.0), (0, 0, 1.0)]
    scores = {}
    for ox, oy, s in cands:
        tot = [edge_score(G, b, ox, oy, s) for _, G, b in imgs]
        scores[(ox, oy, s)] = float(np.nanmean([t[0] for t in tot]))
    # refine around the best at 1 px
    bx, by, bs = max(scores, key=scores.get)
    for ox in range(bx - 2, bx + 3):
        for oy in range(by - 2, by + 3):
            if (ox, oy, 1.0) not in scores:
                scores[(ox, oy, 1.0)] = float(np.nanmean([edge_score(G, b, ox, oy)[0] for _, G, b in imgs]))
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    per_img = {}
    for stem, G, b in imgs:                                     # per-image best offset (consistency check), coarse 2-px grid
        sc = {(ox, oy): edge_score(G, b, ox, oy)[0] for ox in range(-4, 2 * R + 1, 2) for oy in range(-4, R + 1, 2)}
        sc = {k: v for k, v in sc.items() if v == v}
        if sc:
            per_img[stem] = max(sc, key=sc.get)
    best = ranked[0][0]
    out = dict(sx=1.0, sy=1.0, ox=float(best[0]), oy=float(best[1]), score=ranked[0][1],
               top10=[[list(k), v] for k, v in ranked[:10]],
               score_centre_16_8=scores[(16, 8, 1.0)], score_topleft_0_0=scores[(0, 0, 1.0)],
               per_image_best=per_img, n_images=len(imgs), n_boxes=int(sum(edge_score(G, b, *best[:2])[1] for _, G, b in imgs)),
               produced_by="tools/calib_nod_edges.py", split="val")
    json.dump(out, open(g.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_image_best"}, indent=1))
    pi = np.array(list(per_img.values()))
    print("per-image best offsets: median", np.median(pi, 0), "IQR", np.percentile(pi, 75, 0) - np.percentile(pi, 25, 0))


if __name__ == "__main__":
    main()
