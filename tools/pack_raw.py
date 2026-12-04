"""Packs Bayer RAW files into canonical RGGB planes for the learned codec (runs in ~/venvs/paper2, which has rawpy; the training env
does not need rawpy).

Per file (sorted names, split by file with seed 0: train / val / test = 80 / 10 / 10 %):
  - canonical RGGB planes (floor_check.load: one-pixel shift for BGGR / GRBG / GBRG), uint16, shape (4, H/2, W/2);
  - per-plane noise fit var = a (x - black) + b in DN (floor_check.noise_fit);
  - green code density (codes used / codes in the 1st-99th percentile range); < 0.5 marks camera-side quantisation (lossy NEF/ARW).
train / val: CROPS crops of SIZE x SIZE planes at seeded positions (files smaller than SIZE are skipped) -> <name>_c<i>.npy
test:        the full planes -> <name>.npy
meta.json holds, per file: split, maker, model, cfa, black, white, noise (a, b per plane), density, crops.

    ~/venvs/paper2/bin/python -I tools/pack_raw.py --raw-dir /media/PortableHDD/06_Datasets/rawpixls_cc0_sample \
        --out /media/PortableHDD/06_Datasets/rawpixls_cc0_packed
"""
import argparse, glob, json, os, sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floor_check import RAW_EXT, load, noise_fit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--crops", type=int, default=6); ap.add_argument("--size", type=int, default=256)
    g = ap.parse_args()
    os.makedirs(g.out, exist_ok=True)
    man = {}
    mp = os.path.join(g.raw_dir, "MANIFEST.json")
    if os.path.exists(mp):
        man = {m["file"]: m for m in json.load(open(mp))}
    files = sorted(f for f in glob.glob(os.path.join(g.raw_dir, "*")) if f.lower().endswith(RAW_EXT)
                   and not os.path.basename(f).startswith("._"))
    order = np.random.default_rng(0).permutation(len(files))
    split = {}
    for rank, i in enumerate(order):
        split[files[i]] = "train" if rank < 0.8 * len(files) else ("val" if rank < 0.9 * len(files) else "test")
    meta_p = os.path.join(g.out, "meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    for n, f in enumerate(files):
        b = os.path.basename(f); stem = os.path.splitext(b)[0]
        if stem in meta:
            continue
        try:
            planes, cfa, black, white, shape = load(f)
        except Exception as e:
            print("skip", b, str(e)[:80], flush=True); continue
        P = np.stack(planes).astype(np.uint16)
        fits = [noise_fit(p, black, white) for p in planes]
        u = np.unique(P[1]); lo, hi = np.percentile(P[1], [1, 99]).astype(int)
        dens = float(((u >= lo) & (u <= hi)).sum() / max(hi - lo + 1, 1))
        m = dict(file=b, split=split[f], maker=man.get(b, {}).get("maker", ""), model=man.get(b, {}).get("model", ""), cfa=cfa,
                 black=black, white=white, shape=list(P.shape), noise=[dict(a=float(a), b=float(c)) for a, c, _ in fits],
                 density=dens, crops=[])
        if split[f] == "test":
            np.save(os.path.join(g.out, stem + ".npy"), P); m["crops"] = [stem + ".npy"]
        else:
            H, W = P.shape[1:]
            if H < g.size or W < g.size:
                print("too small", b, P.shape, flush=True); continue
            rng = np.random.default_rng(n)                       # seed = file index in the sorted list
            for i in range(g.crops):
                y, x = int(rng.integers(0, H - g.size + 1)), int(rng.integers(0, W - g.size + 1))
                c = f"{stem}_c{i}.npy"; np.save(os.path.join(g.out, c), P[:, y:y + g.size, x:x + g.size]); m["crops"].append(c)
        meta[stem] = m
        json.dump(meta, open(meta_p, "w"), indent=1)
        print(f"{n + 1}/{len(files)} {m['split']:5s} {cfa} dens {dens:.2f} {b}", flush=True)
    cnt = {s: sum(1 for v in meta.values() if v["split"] == s) for s in ("train", "val", "test")}
    print("done:", cnt, flush=True)


if __name__ == "__main__":
    main()
