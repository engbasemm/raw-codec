"""Index of the NOD Nikon D750 subset for rawdet.nod.NODRawNEF (openmmlab env: rawpy is there). Same schema as
tools/index_pascal.py: per image NEF path, split, canonical-RGGB offset, black, white, packed shape, per-plane noise fit
(tools/floor_check.noise_fit), boxes in the 3936 x 2624 reference frame ('boxes_ref'), labels (rawdet.pascal.CLASSES order),
difficult flags (NOD has none: all 0).

Splits are NOD's: train (the seed-0 subset on disk, SUBSET.json), val (design choices), test (reported results only).
Only NEFs present on disk are indexed (the fetcher renames a file from .part only after its CRC check); the count per split is
printed and compared with SUBSET.json, so a partial download is visible.

    python tools/index_nod.py --root /media/PortableHDD/06_Datasets/NOD_Nikon_subset --out <index.json> [--workers 4]
"""
import argparse, json, os, sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
from rawdet.nod import load_coco  # noqa: E402
from rawdet.pascal import read_planes  # noqa: E402
from floor_check import noise_fit  # noqa: E402


B_MIN = 0.26          # noise_fit clamps the intercept at 0.25: at or below this the read-noise term was not measured


def iso_of(nef):
    import io
    import rawpy
    from PIL import Image
    try:
        with rawpy.imread(nef) as r:
            t = r.extract_thumb()
        return int(Image.open(io.BytesIO(t.data)).getexif().get_ifd(0x8769).get(0x8827))
    except Exception:
        return None


def fill_read_noise(idx):
    """Planes whose fitted intercept hit the clamp (the line through mostly bright blocks undershoots at zero signal): the read
    noise b is a camera constant per ISO and plane, so take the median b of the healthy fits at that ISO (nearest ISO in log
    scale if none), then refit the slope a with b fixed on the same binned points (weighted by the points' signal level is not
    needed: plain least squares through the fixed intercept). Returns the number of planes filled."""
    import numpy as np
    healthy = {}
    for e in idx.values():
        for p, n in enumerate(e["noise"]):
            if n["b"] > B_MIN and e.get("iso"):
                healthy.setdefault((e["iso"], p), []).append(n["b"])
    med = {k: float(np.median(v)) for k, v in healthy.items()}
    filled = 0
    for e in idx.values():
        for p, n in enumerate(e["noise"]):
            if n["b"] > B_MIN:
                continue
            isos = [i for (i, q) in med if q == p]
            if not isos or not e.get("iso"):
                continue
            iso = min(isos, key=lambda i: abs(np.log(i) - np.log(e["iso"])))
            b = med[(iso, p)]; x, v = np.array(n["x"]), np.array(n["var"])
            a = float(max((x * (v - b)).sum() / max((x * x).sum(), 1e-9), 1e-6))
            n.update(a=a, b=b, b_from=f"median read noise of healthy fits at ISO {iso}, plane {p}"); filled += 1
    return filled


def one(args):
    stem, nef, split, boxes, labels = args
    try:
        P, off, black, white = read_planes(nef)
    except Exception as e:
        return stem, None, str(e)[:120]
    # Noise-fit block selection for NOD (5 Dec 2026): blocks above the sensor minimum + 1, not above black + 1. D750 values are
    # not clipped at black (minimum 284 for black 600), and at ISO 12800 about half of a night frame is below black, so the
    # black + 1 rule kept only bright blocks: 231 / 1098 images had a degenerate fit (sigma at black = 0.5 DN) or none.
    # Where the black + 1 fit is healthy the two agree within ~10 % in sigma over 0-1000 DN (12-image check, PLAN.md).
    lo = float(P.min()) + 1
    try:
        fits = [noise_fit(p, black, white, lo=lo) for p in P]
    except Exception as e:
        return stem, None, "noise fit: " + str(e)[:100]
    return stem, dict(nef=nef, split=split, offset=list(off), black=black, white=white, shape=list(P.shape), iso=iso_of(nef),
                      noise=[dict(a=float(a), b=float(c), x=pts["x"], var=pts["var"]) for a, c, pts in fits], ann_size=[3936, 2624],
                      boxes_ref=boxes.tolist(), labels=labels.tolist(), difficult=[0] * len(labels),
                      noise_lo=lo), ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--splits", default="train,val,test")
    g = ap.parse_args()
    sub = json.load(open(os.path.join(g.root, "SUBSET.json")))
    jobs, absent = [], {}
    for split in g.splits.split(","):
        ann = load_coco(os.path.join(g.root, "annotations", f"raw_new_Nikon750_{split}.json"))
        for stem, (b, l) in sorted(ann.items()):
            nef = os.path.join(g.root, "Nikon", stem + ".NEF")
            if os.path.exists(nef):
                jobs.append((stem, nef, split, b, l))
            else:
                absent[split] = absent.get(split, 0) + 1
    idx, bad = {}, []
    with Pool(g.workers) as pool:
        for n, (stem, e, err) in enumerate(pool.imap_unordered(one, jobs, chunksize=4)):
            if e is None:
                bad.append(f"{stem} ({err})"); continue
            idx[stem] = e
            if (n + 1) % 200 == 0:
                print(f"{n + 1}/{len(jobs)}", flush=True)
    filled = fill_read_noise(idx)
    left = sum(1 for e in idx.values() for n in e["noise"] if n["b"] <= B_MIN)
    print(f"read noise filled from same-ISO fits: {filled} planes; still unmeasured: {left}")
    json.dump(idx, open(g.out, "w"))
    cnt = {s: sum(1 for e in idx.values() if e["split"] == s) for s in g.splits.split(",")}
    want = {s: sub[s] for s in cnt}
    print(f"indexed {len(idx)} {cnt} of SUBSET {want}; unreadable {len(bad)}: {bad[:10]}; not on disk (incl. train outside the "
          f"subset) {absent}")


if __name__ == "__main__":
    main()
