"""Where is NOD's 3936 x 2624 annotation frame in the 3968 x 2640 rawpy/sensor grid? Third method (4 Dec 2026), after the
camera-JPEG registration (rejected: per-image lens correction) and the box-edge score (too weak on night images, 2 % contrast).

A COCO-pretrained detector (torchvision Faster R-CNN R50-FPN, public weights) runs on NOD's rawpy JPEGs (3968 x 2640, the sensor
grid). Its boxes do not know the annotation frame, so for matched pairs (same class, IoU >= 0.5, score >= 0.7) the median of
(predicted - annotated) edge coordinates measures the frame: equal left/right (top/bottom) shifts = a translation (ox, oy);
a difference growing with position = a scale. Val images only. Output JSON with the medians, their bootstrap intervals and the fit.

    python tools/calib_nod_detector.py --jpg-dir <rawpy JPGs> --ann <raw_new_Nikon750_val.json> --out <json>
"""
import argparse, glob, json, os

import numpy as np
import torch
import torchvision
from PIL import Image


def iou(a, b):
    x1, y1 = np.maximum(a[0], b[0]), np.maximum(a[1], b[1]); x2, y2 = np.minimum(a[2], b[2]), np.minimum(a[3], b[3])
    i = max(x2 - x1, 0) * max(y2 - y1, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jpg-dir", required=True); ap.add_argument("--ann", required=True); ap.add_argument("--out", required=True)
    g = ap.parse_args()
    torch.set_num_threads(4)
    m = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT").eval()
    d = json.load(open(g.ann)); G = {}
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]; G.setdefault(a["image_id"], []).append((a["category_id"], np.array([x, y, x + w, y + h], float)))
    pairs = []
    for f in sorted(glob.glob(os.path.join(g.jpg_dir, "*.JPG"))):
        s = os.path.splitext(os.path.basename(f))[0]
        if s not in G:
            continue
        a = np.asarray(Image.open(f).convert("RGB"), np.float32) / 255
        a = np.clip((a / max(np.percentile(a, 99.5), 1e-3)) ** 0.6, 0, 1)            # brighten (geometry unchanged)
        with torch.no_grad():
            o = m([torch.from_numpy(a).permute(2, 0, 1)])[0]
        P = [(int(l), b.numpy()) for l, b, sc in zip(o["labels"], o["boxes"], o["scores"]) if sc >= 0.7 and int(l) in (1, 2, 3)]
        for c, gb in G[s]:
            # exclude boxes touching the annotation frame's border (clipped there)
            if gb[0] <= 1 or gb[1] <= 1 or gb[2] >= 3935 or gb[3] >= 2623:
                continue
            cand = [(iou(gb, pb), pb) for pc, pb in P if pc == c]
            if cand:
                v, pb = max(cand, key=lambda t: t[0])
                if v >= 0.5:
                    pairs.append(dict(img=s, cls=c, gt=gb.tolist(), pred=pb.tolist(), iou=float(v)))
        print(s, len(pairs), flush=True)
    D = np.array([np.subtract(p["pred"], p["gt"]) for p in pairs]); GT = np.array([p["gt"] for p in pairs])
    rng = np.random.default_rng(0)
    boot = np.array([np.median(D[rng.integers(0, len(D), len(D))], 0) for _ in range(2000)])
    # fit u_pred = s * x_gt + o separately for x (left and right edges) and y
    fx = np.polyfit(np.r_[GT[:, 0], GT[:, 2]], np.r_[GT[:, 0] + D[:, 0], GT[:, 2] + D[:, 2]], 1)
    fy = np.polyfit(np.r_[GT[:, 1], GT[:, 3]], np.r_[GT[:, 1] + D[:, 1], GT[:, 3] + D[:, 3]], 1)
    out = dict(n_pairs=len(pairs), median_shift_x1_y1_x2_y2=np.median(D, 0).tolist(),
               ci95=np.percentile(boot, [2.5, 97.5], 0).tolist(),
               ox=float(np.median(np.r_[D[:, 0], D[:, 2]])), oy=float(np.median(np.r_[D[:, 1], D[:, 3]])),
               linear_fit_x=fx.tolist(), linear_fit_y=fy.tolist(), pairs=pairs,
               produced_by="tools/calib_nod_detector.py", split="val", detector="torchvision fasterrcnn_resnet50_fpn COCO")
    json.dump(out, open(g.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "pairs"}, indent=1))


if __name__ == "__main__":
    main()
