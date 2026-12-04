"""Floor check for paper 2 (no learning, no GPU): how many bits does a sensor RAW cost when every pixel must stay within
k * sigma(x) of the original (sigma = that image's own measured noise at level x)?

The floor is a fixed scheme: a non-uniform integer quantiser built from the noise model (guaranteed bound, see bins()), whose
bin indices are then coded losslessly by standard coders. A learned codec in paper 2 must beat this floor to be worth it.

Per NEF file:
  1. rawpy: visible Bayer mosaic (uint16 DN), CFA pattern, black level, white level. The mosaic is shifted to canonical RGGB
     (one-pixel crop, "Bayer unification") and split into four quarter planes R, G1, G2, B.
  2. Noise model per plane: 8x8 blocks, robust variance (1.4826 MAD)^2 of horizontal neighbour differences within the plane / 2,
     blocks with clipped pixels dropped; 12 quantile bins of block mean; per bin the 25th percentile of block variances (texture
     rejection) / 0.757 (its bias for pure Gaussian noise, as paper 1's noise_vst.py); weighted fit var = a (x - black) + b,
     a, b >= small floors. sigma(x) = sqrt(var).
  3. For each k: per plane an integer quantiser whose every bin [lo, hi] has a representative r with r - lo <= k sigma(lo) and
     hi - r <= k sigma(r). With sigma non-decreasing, every x in the bin satisfies |x - r| <= k sigma(x) (proof in bins()).
     The reconstruction is checked on every pixel; the fraction outside the bound must be 0.
  4. Coders on the index planes (tiled 2x2 into one image) and, for reference, on the mosaic as stored: PNG (16 bit), JPEG-LS
     lossless (CharLS), JPEG XL lossless (effort 7). JPEG-LS near-lossless with a constant NEAR = floor(k * min sigma) is the
     standard fixed-L-infinity baseline (it also meets the noise bound, at a tighter error everywhere).
Bits per pixel = coded bits / number of sensor pixels. Real bitstreams (encoded, decoded, compared), no entropy estimates.

    ~/venvs/paper2/bin/python tools/floor_check.py --nef-dir <dir> --n 60 --out evidence/floor_check
"""
import argparse, glob, json, os, time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
try:
    import imagecodecs as ic
except ImportError:                 # the openmmlab env (index tools) needs only noise_fit / load
    ic = None
import rawpy

KS = [0.0, 0.25, 0.5, 1.0]
RAW_EXT = (".nef", ".nrw", ".cr2", ".cr3", ".arw", ".srw", ".rw2", ".orf", ".pef", ".dng", ".raf", ".3fr", ".iiq", ".mos",
           ".erf", ".kdc", ".dcr", ".mrw", ".rwl", ".x3f", ".gpr")


def load(path):
    with rawpy.imread(path) as r:
        if r.raw_pattern is None or r.raw_pattern.shape != (2, 2) or r.raw_image_visible.ndim != 2:
            raise ValueError("not a 2x2 Bayer mosaic")
        m = r.raw_image_visible.astype(np.int64)
        pat = r.raw_pattern.copy()                       # 2x2 indices into color_desc
        desc = r.color_desc.decode()
        black = np.array(r.black_level_per_channel, dtype=float)
        white = int(r.white_level)
    white = max(white, int(m.max()))   # some files hold codes above the declared white level (Panasonic 4097 vs 4095, Pentax K-S2
                                       # 4095 vs 3839); the quantiser must cover every code, or those pixels leave the bound
    names = [desc[pat[i, j]] for i in (0, 1) for j in (0, 1)]   # e.g. ['R','G','G','B']
    # canonical RGGB: find the offset (dy, dx) whose 2x2 block reads R G / G B
    for dy in (0, 1):
        for dx in (0, 1):
            blk = [names[((i + dy) % 2) * 2 + (j + dx) % 2] for i in (0, 1) for j in (0, 1)]
            if blk[0] == "R" and blk[3] == "B":
                m = m[dy:, dx:]
                m = m[: m.shape[0] // 2 * 2, : m.shape[1] // 2 * 2]
                planes = [m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2]]
                return planes, "".join(names), float(np.mean(black)), white, m.shape
    raise ValueError(f"unexpected CFA {names}")


def noise_fit(p, black, white, lo=None):
    """lo: lowest unclipped value for block selection (default black + 1; NOD index uses the sensor minimum + 1 as a fallback
    for night frames where no 8 x 8 block lies fully above black, since D750 values are not clipped at black)."""
    h, w = p.shape[0] // 8 * 8, p.shape[1] // 8 * 8
    b = p[:h, :w].reshape(h // 8, 8, w // 8, 8).swapaxes(1, 2).reshape(-1, 64).astype(float)
    ok = (b.min(1) > (black + 1 if lo is None else lo)) & (b.max(1) < white - 1)
    b = b[ok]
    d = (b.reshape(-1, 8, 8)[:, :, 1:] - b.reshape(-1, 8, 8)[:, :, :-1]).reshape(len(b), -1) / np.sqrt(2)
    mad = np.median(np.abs(d - np.median(d, 1, keepdims=True)), 1)
    v, mu = (1.4826 * mad) ** 2, b.mean(1) - black
    qs = np.quantile(mu, np.linspace(0, 1, 13))
    xs, vs, ns = [], [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        sel = (mu >= lo) & (mu <= hi)
        if sel.sum() >= 30:
            xs.append(mu[sel].mean()); vs.append(np.percentile(v[sel], 25) / 0.757); ns.append(sel.sum())
    xs, vs, ns = map(np.array, (xs, vs, ns))
    A = np.stack([xs, np.ones_like(xs)], 1) * np.sqrt(ns)[:, None]
    a, c = np.linalg.lstsq(A, vs * np.sqrt(ns), rcond=None)[0]
    return max(a, 1e-6), max(c, 0.25), dict(x=xs.tolist(), var=vs.tolist())   # sigma >= 0.5 DN floor


def bins(k, a, c, black, white):
    """Integer quantiser for |x - r| <= k sigma(x), sigma(x) = sqrt(a max(x - black, 0) + c), non-decreasing in x.
    Bin [lo, hi], r = lo + floor(k sigma(lo)), hi = r + floor(k sigma(r)).
    x in [lo, r]: r - x <= r - lo = floor(k sigma(lo)) <= k sigma(x) because sigma(x) >= sigma(lo).
    x in [r, hi]: x - r <= floor(k sigma(r)) <= k sigma(x) because sigma(x) >= sigma(r)."""
    sig = lambda x: np.sqrt(a * max(x - black, 0.0) + c)
    lut_idx = np.zeros(white + 1, np.int64); reps = []
    lo = 0
    while lo <= white:
        r = min(lo + int(np.floor(k * sig(lo))), white)
        hi = min(r + int(np.floor(k * sig(r))), white)
        lut_idx[lo:hi + 1] = len(reps); reps.append(r)
        lo = hi + 1
    return lut_idx, np.array(reps, np.int64)


def tile(planes):
    return np.block([[planes[0], planes[1]], [planes[2], planes[3]]])


def code(img, coder):
    """Encode, decode, check exact; return bits."""
    a = img.astype(np.uint16)
    if coder == "png":
        s = ic.png_encode(a, level=9); d = ic.png_decode(s)
    elif coder == "jpegls":
        s = ic.jpegls_encode(a); d = ic.jpegls_decode(s)
    elif coder == "jpegxl":
        s = ic.jpegxl_encode(a, lossless=True, effort=7, numthreads=4); d = ic.jpegxl_decode(s)
    else:
        raise ValueError(coder)
    assert np.array_equal(np.asarray(d).reshape(a.shape), a), coder
    return 8 * len(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nef-dir", required=True); ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", required=True)
    g = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(g.nef_dir, "*")) if f.lower().endswith(RAW_EXT)
                   and not os.path.basename(f).startswith("._"))
    if len(files) > g.n:                             # fixed random subset (seed 0), not the first names alphabetically
        files = sorted(np.random.default_rng(0).choice(files, g.n, replace=False).tolist())
    rows = []
    for f in files:
        t0 = time.time()
        try:
            planes, cfa, black, white, shape = load(f)
        except Exception as e:                       # e.g. the file cut at the end of the archive part
            print("skip", os.path.basename(f), e, flush=True); continue
        npx = shape[0] * shape[1]
        fits = [noise_fit(p, black, white) for p in planes]
        row = dict(file=os.path.basename(f), cfa=cfa, black=black, white=white, shape=list(shape),
                   nef_bpp=8 * os.path.getsize(f) / npx, distinct=int(len(np.unique(planes[1]))),
                   noise=[dict(a=fa, c=fc) for fa, fc, _ in fits], res={})
        mosaic = tile(planes)
        for coder in ("png", "jpegls", "jpegxl"):
            row["res"][f"stored_{coder}"] = code(mosaic, coder) / npx
        for k in KS[1:]:
            idx, rec, outside, maxerr_sig = [], [], 0, 0.0
            for p, (fa, fc, _) in zip(planes, fits):
                lut, reps = bins(k, fa, fc, black, white)
                q = lut[np.clip(p, 0, white)]
                r = reps[q]
                sig = np.sqrt(fa * np.maximum(p - black, 0) + fc)
                err = np.abs(r - p)
                outside += int((err > k * sig + 1e-9).sum()); maxerr_sig = max(maxerr_sig, float((err / sig).max()))
                idx.append(q)
            ii = tile(idx)
            for coder in ("png", "jpegls", "jpegxl"):
                row["res"][f"k{k}_{coder}"] = code(ii, coder) / npx
            row["res"][f"k{k}_outside"] = outside
            row["res"][f"k{k}_maxerr_sigma"] = maxerr_sig
            near = int(np.floor(k * min(np.sqrt(fc) for _, fc, _ in fits)))
            if near >= 1:
                s = ic.jpegls_encode(mosaic.astype(np.uint16), level=near); d = np.asarray(ic.jpegls_decode(s)).astype(np.int64)
                assert np.abs(d - mosaic).max() <= near
                row["res"][f"k{k}_jpegls_near{near}"] = 8 * len(s) / npx
        row["seconds"] = time.time() - t0
        rows.append(row)
        print(row["file"], cfa, f"distinct G {row['distinct']}", {k: round(v, 3) for k, v in row["res"].items()
              if not k.endswith(("outside", "sigma"))}, f"{row['seconds']:.0f}s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(g.out)), exist_ok=True)
    json.dump(rows, open(g.out + ".json", "w"), indent=1)
    keys = sorted({k for r in rows for k in r["res"]})
    L = [f"# produced by tools/floor_check.py from {len(rows)} RAW files of {g.nef_dir}; bits per sensor pixel, real bitstreams",
         "# kX = every pixel within X * sigma(x) of the original (sigma: the image's own noise fit); outside must be 0"]
    for k in keys:
        v = np.array([r["res"][k] for r in rows if k in r["res"]], float)
        L.append(f"{k:28s} n {len(v):3d}  mean {v.mean():8.3f}  median {np.median(v):8.3f}  min {v.min():8.3f}  max {v.max():8.3f}")
    L.append(f"RAW file as stored: mean {np.mean([r['nef_bpp'] for r in rows]):.3f} bpp; CFA {sorted({r['cfa'] for r in rows})}")
    open(g.out + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
