"""CFA survey for paper 2 (no learning, no GPU): what the colour-filter layout tells a codec about the four planes.

Per RAW file (any 2x2 Bayer format rawpy reads; X-Trans / Foveon / linear DNG are skipped and listed):
  - the CFA pattern as stored (RGGB, BGGR, GRBG, GBRG) and the shift used to unify it to canonical RGGB (floor_check.load);
  - black and white levels, effective bit depth, how many code values the green plane uses, and their density in the bulk of the
    histogram (1st-99th percentile; density well below 1 means the camera already quantised the data, e.g. lossy NEF / ARW);
  - per-plane noise fit var = a (x - black) + b (floor_check.noise_fit);
  - inter-plane structure, on black-subtracted unclipped pixels:
      corr_lp  correlation of the planes themselves (G1-G2, R-G1, B-G1): mostly scene brightness;
      corr_hp  correlation of their high-pass parts (each plane minus its 3x3 mean): the part a cross-plane predictor can use;
      gain     R/G1 and B/G1 mean ratios (white balance of the scene);
      pred     residual energy of predicting G2 from the mean of its four G1 neighbours, relative to predicting it from its own
               left neighbour in G2 (< 1: the other green plane predicts better than the plane itself).
These are descriptive statistics of the data (no rate is claimed from them); rates come only from real bitstreams (floor_check).

    ~/venvs/paper2/bin/python tools/cfa_survey.py --raw-dir <dir> --out evidence/cfa_survey_rawpixls [--manifest <dir>/MANIFEST.json]
"""
import argparse, glob, json, os, sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import rawpy
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floor_check import RAW_EXT, load, noise_fit  # noqa: E402


def hp(p):
    p = p.astype(float)
    return p - uniform_filter(p, 3, mode="reflect")


def corr(a, b, m):
    a, b = a[m], b[m]
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def survey(path):
    with rawpy.imread(path) as r:
        raw_type = str(r.raw_type).split(".")[-1]
        stored = r.color_desc.decode()
    planes, cfa, black, white, shape = load(path)
    R, G1, G2, B = [p.astype(float) for p in planes]
    ok = np.ones(R.shape, bool)
    for p in (R, G1, G2, B):
        ok &= (p > black + 1) & (p < white - 1)
    Rb, G1b, G2b, Bb = [p - black for p in (R, G1, G2, B)]
    hps = [hp(p) for p in (R, G1, G2, B)]
    u = np.unique(planes[1]); gaps = np.diff(u)
    lo, hi = np.percentile(planes[1], [1, 99]).astype(int)
    dense = float(((u >= lo) & (u <= hi)).sum() / max(hi - lo + 1, 1))   # share of codes used in the bulk of the histogram
    # G2 sits at (2i+1, 2j) in the RGGB mosaic; its four G1 neighbours are G1[i, j-1], G1[i, j], G1[i+1, j-1], G1[i+1, j]
    g1 = G1b
    nb = (g1[:-1, :-1] + g1[:-1, 1:] + g1[1:, :-1] + g1[1:, 1:]) / 4          # aligned to G2[:-1, 1:]
    g2 = G2b[:-1, 1:]
    m2 = ok[:-1, 1:] & ok[:-1, :-1]
    cross = np.mean((g2 - nb)[m2] ** 2)
    own = np.mean((g2 - G2b[:-1, :-1])[m2] ** 2)                              # left neighbour in the same plane
    fits = [noise_fit(p, black, white) for p in planes]
    return dict(cfa=cfa, colour_desc=stored, raw_type=raw_type, shape=list(shape), black=black, white=white,
                bits=int(np.ceil(np.log2(white + 1))), used_codes_G=int(len(u)),
                code_range_G=int(u.max() - u.min() + 1), max_gap_G=int(gaps.max()) if len(gaps) else 0, code_density_G=dense,
                unclipped=float(ok.mean()),
                noise=[dict(a=float(a), b=float(b)) for a, b, _ in fits],
                corr_lp=dict(G1G2=corr(G1b, G2b, ok), RG1=corr(Rb, G1b, ok), BG1=corr(Bb, G1b, ok)),
                corr_hp=dict(G1G2=corr(hps[1], hps[2], ok), RG1=corr(hps[0], hps[1], ok), BG1=corr(hps[3], hps[1], ok)),
                gain=dict(R_G1=float(Rb[ok].mean() / G1b[ok].mean()), B_G1=float(Bb[ok].mean() / G1b[ok].mean()),
                          G2_G1=float(G2b[ok].mean() / G1b[ok].mean())),
                pred_G2_cross_over_own=float(cross / own) if own > 0 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=None)
    g = ap.parse_args()
    meta = {}
    if g.manifest and os.path.exists(g.manifest):
        meta = {m["file"]: m for m in json.load(open(g.manifest))}
    files = sorted(f for f in glob.glob(os.path.join(g.raw_dir, "*")) if f.lower().endswith(RAW_EXT)
                   and not os.path.basename(f).startswith("._"))
    rows, skipped = [], []
    for f in files:
        b = os.path.basename(f)
        try:
            row = survey(f)
        except Exception as e:
            skipped.append(dict(file=b, reason=str(e)[:120])); print("skip", b, e, flush=True); continue
        m = meta.get(b, {})
        row.update(file=b, maker=m.get("maker", ""), model=m.get("model", ""), mode=m.get("mode", ""))
        rows.append(row)
        print(f"{row['maker']:10s} {row['model'][:22]:22s} {row['cfa']} {row['bits']:2d}b codes {row['used_codes_G']:5d}"
              f" dens {row['code_density_G']:.2f} hpG1G2 {row['corr_hp']['G1G2']:.2f} hpRG {row['corr_hp']['RG1']:.2f}"
              f" hpBG {row['corr_hp']['BG1']:.2f} predG2 {row['pred_G2_cross_over_own']:.2f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(g.out)), exist_ok=True)
    json.dump(dict(rows=rows, skipped=skipped), open(g.out + ".json", "w"), indent=1)

    def stat(key, sub=None, sel=None):
        v = np.array([(r[key][sub] if sub else r[key]) for r in rows if sel is None or sel(r)], float)
        v = v[np.isfinite(v)]
        return f"n {len(v):3d} median {np.median(v):7.3f} q25 {np.percentile(v, 25):7.3f} q75 {np.percentile(v, 75):7.3f}" if len(v) else "n 0"

    L = [f"# produced by tools/cfa_survey.py from {len(rows)} Bayer RAW files in {g.raw_dir} ({len(skipped)} skipped: not 2x2 Bayer or unreadable)",
         "# descriptive statistics only; no rate is claimed from them"]
    cfas = sorted({r["cfa"] for r in rows})
    L.append("CFA as stored: " + ", ".join(f"{c} {sum(r['cfa'] == c for r in rows)}" for c in cfas))
    L.append("bit depth: " + ", ".join(f"{b}b {sum(r['bits'] == b for r in rows)}" for b in sorted({r['bits'] for r in rows})))
    L.append(f"green code density (codes used / codes in 1st-99th percentile range): {stat('code_density_G')}")
    L.append(f"files with density < 0.5 (camera-side quantisation, e.g. lossy NEF/ARW curves): {sum(r['code_density_G'] < 0.5 for r in rows)}")
    for k in ("G1G2", "RG1", "BG1"):
        L.append(f"corr_lp {k:5s} {stat('corr_lp', k)}")
        L.append(f"corr_hp {k:5s} {stat('corr_hp', k)}")
    for k in ("R_G1", "B_G1", "G2_G1"):
        L.append(f"gain    {k:5s} {stat('gain', k)}")
    L.append(f"pred G2 from G1 neighbours / from own left neighbour: {stat('pred_G2_cross_over_own')}")
    for c in cfas:
        L.append(f"  {c}: corr_hp G1G2 {stat('corr_hp', 'G1G2', lambda r: r['cfa'] == c)}")
    open(g.out + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
