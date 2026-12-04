"""Per-image mapping from NOD's annotation frame (3936 x 2624, the camera JPEG) to the NEF sensor grid (3968 x 2640),
u = sx x + ox, v = sy y + oy, measured for EVERY image by registering its RAW against the JPEG embedded in the same NEF.

Why per image (decided by the author, 5 Dec 2026): the boxes were drawn on the camera JPEG (declared size 3936 x 2624, every box
clipped to it; detector check: scale slope CI excludes 1, tools/calib_nod_detector.py), and the camera's lens correction makes the
JPEG-to-sensor mapping vary per image (tools/calib_nod_boxes.py on 6 val images: spread 26 x 65 px around the median).

Method (faster than calib_nod_boxes.py, same cost function, register() of calib_pascal_boxes.py):
  1. one start at the median mapping of evidence/nod/calib_val30.json, JPEG box-averaged by D = 8;
  2. refine at D = 4 from the D = 8 result.
Checks per image: the correlation score >= --min-score and the corners within --max-dev sensor px of the median mapping;
otherwise the image is flagged and the loader uses the median mapping for it (counted in the output).
Labels are never read, so the mapping is preprocessing and is run on every split, test included.

    python tools/calib_nod_perimage.py --index <nod index.json> --seed-calib evidence/nod/calib_val30.json --out <json> [--workers 2]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
from calib_nod_boxes import thumb, W, H  # noqa: E402
from calib_pascal_boxes import green_sensor, register, to_ref  # noqa: E402
from rawdet.pascal import read_planes  # noqa: E402

MED = None


def corners_dev(p, m):
    """Largest displacement (sensor px) between two mappings over the frame corners."""
    xs, ys = np.array([0, W, 0, W]), np.array([0, 0, H, H])
    return float(max(np.abs((p[0] - m[0]) * xs + p[2] - m[2]).max(), np.abs((p[1] - m[1]) * ys + p[3] - m[3]).max()))


def one(args):
    stem, nef = args
    t0 = time.time()
    try:
        P, off, _, _ = read_planes(nef); G, off = green_sensor(P, off)
        p = np.array(MED, float)
        for D in (8, 4):
            ref = to_ref(thumb(nef, D))
            x, sc = register(G, off, ref, x0=np.array([p[0] * D, p[1] * D, p[2], p[3]]), starts=(0,))
            p = np.array([x[0] / D, x[1] / D, x[2], x[3]])
        return dict(stem=stem, sx=p[0], sy=p[1], ox=p[2], oy=p[3], score=sc, dev_px=corners_dev(p, MED), sec=time.time() - t0)
    except Exception as e:                                            # unreadable file: flagged, loader uses the median
        return dict(stem=stem, error=repr(e), sec=time.time() - t0)


def init(med):
    global MED
    MED = med
    os.environ["OMP_NUM_THREADS"] = "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--seed-calib", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-score", type=float, default=0.5); ap.add_argument("--max-dev", type=float, default=60.0)
    g = ap.parse_args()
    s = json.load(open(g.seed_calib)); med = [s["sx"], s["sy"], s["ox"], s["oy"]]
    idx = json.load(open(g.index))
    done = json.load(open(g.out))["images"] if os.path.exists(g.out) else {}      # resumable
    todo = [(k, e["nef"]) for k, e in sorted(idx.items()) if k not in done or "error" in done[k]]
    if g.limit:
        todo = todo[: g.limit]
    print(f"{len(done)} done, {len(todo)} to do, median {med}", flush=True)

    def save():
        ok = {k: r for k, r in done.items() if "error" not in r and r["score"] >= g.min_score and r["dev_px"] <= g.max_dev}
        out = dict(sx=med[0], sy=med[1], ox=med[2], oy=med[3], fallback="median of " + g.seed_calib,
                   images={k: dict(done[k], use=k in ok) for k in sorted(done)},
                   n=len(done), n_used=len(ok), n_flagged=len(done) - len(ok), min_score=g.min_score, max_dev_px=g.max_dev,
                   produced_by="tools/calib_nod_perimage.py")
        json.dump(out, open(g.out + ".tmp", "w"), indent=1); os.replace(g.out + ".tmp", g.out)
        return out

    with Pool(g.workers, initializer=init, initargs=(med,)) as pool:
        for i, r in enumerate(pool.imap_unordered(one, todo)):
            done[r["stem"]] = r
            print(r, flush=True)
            if i % 10 == 9:
                save()
    out = save()
    A = np.array([[r["sx"], r["sy"], r["ox"], r["oy"]] for r in out["images"].values() if r["use"]])
    if len(A):
        print("used", out["n_used"], "flagged", out["n_flagged"], "median", np.median(A, 0).round(4), "IQR",
              (np.percentile(A, 75, 0) - np.percentile(A, 25, 0)).round(4))


if __name__ == "__main__":
    main()
