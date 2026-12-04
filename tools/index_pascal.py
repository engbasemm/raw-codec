"""Index of PASCAL RAW NEFs for rawdet.pascal.PascalRawNEF (openmmlab env: rawpy is there).

Splits: the official ones paper 1 used. trainval/train.txt (2,129) -> 'train' and 'val'; trainval/val.txt (2,130) -> 'test'.
'val' is a held-out 10 % of train.txt (seed 0) for design choices; the test split is used only for reported results.
Per image: NEF path, canonical-RGGB offset, black, white, packed shape, per-plane noise fit (tools/floor_check.noise_fit, the
same fit as the raw.pixls.us codec data), boxes in the 600 x 400 annotation frame, labels, difficult flags.

    python tools/index_pascal.py --nef-root <extracted PASCALRAW> --ann <PASCALRAW/annotations> \
        --split-dir <data/PASCAL_RAW/trainval> --out <index.json> [--workers 4]
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
from rawdet.pascal import parse_voc, read_planes  # noqa: E402
from floor_check import noise_fit  # noqa: E402


def one(args):
    stem, nef, xml, split = args
    try:
        P, off, black, white = read_planes(nef)
    except Exception as e:
        return stem, None, str(e)[:120]
    fits = [noise_fit(p, black, white) for p in P]
    boxes, labels, diff, wh = parse_voc(xml)
    return stem, dict(nef=nef, split=split, offset=list(off), black=black, white=white, shape=list(P.shape),
                      noise=[dict(a=float(a), b=float(c)) for a, c, _ in fits], ann_size=list(wh),
                      boxes600=boxes.tolist(), labels=labels.tolist(), difficult=diff.astype(int).tolist()), ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nef-root", required=True); ap.add_argument("--ann", required=True)
    ap.add_argument("--split-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1); ap.add_argument("--workers", type=int, default=4)
    g = ap.parse_args()
    nefs = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(g.nef_root, "**", "*"), recursive=True)
            if f.lower().endswith(".nef") and not os.path.basename(f).startswith("._")}
    train = [l.strip() for l in open(os.path.join(g.split_dir, "train.txt")) if l.strip()]
    test = [l.strip() for l in open(os.path.join(g.split_dir, "val.txt")) if l.strip()]
    assert not set(train) & set(test)
    perm = np.random.default_rng(0).permutation(len(train)); nval = int(round(g.val_frac * len(train)))
    split = {s: "train" for s in train}
    for i in perm[:nval]:
        split[train[i]] = "val"
    split.update({s: "test" for s in test})
    jobs, missing = [], []
    for stem, sp in sorted(split.items()):
        xml = os.path.join(g.ann, stem + ".xml")
        if stem not in nefs or not os.path.exists(xml):
            missing.append(stem); continue
        jobs.append((stem, nefs[stem], xml, sp))
    idx = {}
    with Pool(g.workers) as pool:
        for n, (stem, e, err) in enumerate(pool.imap_unordered(one, jobs, chunksize=4)):
            if e is None:
                missing.append(f"{stem} ({err})"); continue
            idx[stem] = e
            if (n + 1) % 200 == 0:
                print(f"{n + 1}/{len(jobs)}", flush=True)
    json.dump(idx, open(g.out, "w"))
    cnt = {s: sum(1 for e in idx.values() if e["split"] == s) for s in ("train", "val", "test")}
    print(f"indexed {len(idx)} ({cnt}); missing or unreadable {len(missing)}: {missing[:10]}")


if __name__ == "__main__":
    main()
