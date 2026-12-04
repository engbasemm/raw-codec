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
    return stem, dict(nef=nef, split=split, offset=list(off), black=black, white=white, shape=list(P.shape),
                      noise=[dict(a=float(a), b=float(c)) for a, c, _ in fits], ann_size=[3936, 2624],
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
    json.dump(idx, open(g.out, "w"))
    cnt = {s: sum(1 for e in idx.values() if e["split"] == s) for s in g.splits.split(",")}
    want = {s: sub[s] for s in cnt}
    print(f"indexed {len(idx)} {cnt} of SUBSET {want}; unreadable {len(bad)}: {bad[:10]}; not on disk (incl. train outside the "
          f"subset) {absent}")


if __name__ == "__main__":
    main()
