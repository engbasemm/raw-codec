"""Noise limit with a clean reference (SIDD-CC RAW subset; paper 2, development analysis, not a result split).

Per instance (one noisy/clean pair): noisy codes y = round(noisy (W - B) + B) (integrality is checked and reported), clean value
mu = gt (W - B) + B (gt = mean of ~150 aligned frames, so its own noise is ~sigma/12 and is neglected). Bayer unified to RGGB
from cfa_str and packed into 4 planes; the analysis uses a centred crop of CROP x CROP per plane (fixed rule).
  - sigma_fit: the codec's noise fit on the noisy plane alone (tools/floor_check.noise_fit, as used for the floor and the codec);
  - sigma_true: variance of y - mu in 16 quantile bins of mu, fitted var = a mu' + c (weighted least squares), mu' = mu - B;
  - for each k, with the codec's quantiser (bins from sigma_fit):
      floor      JPEG XL lossless on the index planes (real bitstream, decoded and checked)
      lim_proxy  the estimate used so far: E H(q(round(x + n))), x = observed code, n ~ N(0, sigma_fit^2)
      lim_true   the same with the clean value and the true noise: mu = gt, n ~ N(0, sigma_true^2)
      lim_emp    as lim_true, with the measured law of the normalised noise (y - mu) / sigma_true of the plane (empirical CDF,
                 pooled over levels) instead of a Gaussian: the Gaussian has the largest entropy for its variance, so lim_true
                 over-estimates the limit when the real noise is heavy-tailed
      lim_emp_strat  as lim_emp, with one empirical law per level stratum (4 quantile strata of mu): checks that pooling one CDF
                 over all levels does not manufacture room (supervisor review v1.2, N1)
      ce_true    realised code length -log2 P(q(y) | mu) under N(mu, sigma_true^2): what a coder that knew mu and the noise
                 law would spend on these very pixels (checks the Gaussian model against the real noise)
Pixels whose y is clipped (y <= 0 or y >= W) are kept in the rates and excluded from the variance fit.

    ~/venvs/paper2/bin/python -I tools/noise_sidd.py --data /media/PortableHDD/06_Datasets/SIDD_CC_raw_subset \
        --out evidence/noise_sidd.json [--max 0]
"""
import argparse, glob, json, os, sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import scipy.io
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floor_check import bins, code, noise_fit, tile  # noqa: E402

KS = [0.0, 0.25, 0.5, 1.0]
CROP = 512


def rggb(m, cfa):
    for dy in (0, 1):
        for dx in (0, 1):
            blk = [cfa[((i + dy) % 2) * 2 + (j + dx) % 2] for i in (0, 1) for j in (0, 1)]
            if blk[0] == "r" and blk[3] == "b":
                m = m[dy:, dx:]; m = m[: m.shape[0] // 2 * 2, : m.shape[1] // 2 * 2]
                return [m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2]]
    raise ValueError(cfa)


def centre(p):
    h, w = p.shape; y0, x0 = (h - CROP) // 2, (w - CROP) // 2
    return p[y0:y0 + CROP, x0:x0 + CROP]


def edges(lut, white):
    """lower / upper code of every bin, by bin index."""
    n = lut.max() + 1; lo = np.full(n, white + 1); hi = np.full(n, -1)
    np.minimum.at(lo, lut, np.arange(white + 1)); np.maximum.at(hi, lut, np.arange(white + 1))
    lo = lo.astype(float) - 0.5; hi = hi.astype(float) + 0.5; lo[0] = -np.inf; hi[-1] = np.inf
    return lo, hi


def bin_probs(mu, s, lo, hi, starts, cdf=ndtr):
    """P(bin j | mu) for the bins within +-8 sigma; returns (p matrix rows, first-bin index)."""
    j0 = np.clip(np.searchsorted(starts, mu - 8 * s - 2) - 1, 0, len(lo) - 1)
    j1 = np.clip(np.searchsorted(starts, mu + 8 * s + 2) + 1, 1, len(lo))
    span = int((j1 - j0).max()); J = j0[:, None] + np.arange(span)[None]; ok = J < len(lo); J = np.minimum(J, len(lo) - 1)
    p = (cdf((hi[J] - mu[:, None]) / s[:, None]) - cdf((lo[J] - mu[:, None]) / s[:, None])) * ok
    return p / p.sum(1, keepdims=True), j0


def entropy(mu, s, lut, white, cdf=ndtr):
    lo, hi = edges(lut, white); starts = (lo + 0.5); starts[0] = 0
    # group by (mu, s) on a 1/8 DN grid to keep the cost low
    key = np.round(mu * 8).astype(np.int64); u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    su = np.zeros(len(u)); np.add.at(su, inv, s); su /= cnt
    p, _ = bin_probs(u / 8.0, su, lo, hi, starts, cdf)
    h = -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0)).sum(1)
    return float((h * cnt).sum() / cnt.sum())


def cross_entropy(y, mu, s, lut, white):
    lo, hi = edges(lut, white); j = lut[y]
    p = ndtr((hi[j] - mu) / s) - ndtr((lo[j] - mu) / s)
    return float(np.mean(-np.log2(np.clip(p, 1e-12, 1))))


def true_fit(y, mu, black, white):
    ok = (y > 0) & (y < white)
    e, m = (y - mu)[ok], (mu - black)[ok]
    qs = np.quantile(m, np.linspace(0, 1, 17)); xs, vs, ns = [], [], []
    for a, b in zip(qs[:-1], qs[1:]):
        sel = (m >= a) & (m <= b)
        if sel.sum() > 200:
            xs.append(m[sel].mean()); vs.append(e[sel].var()); ns.append(sel.sum())
    xs, vs, ns = map(np.array, (xs, vs, ns))
    A = np.stack([xs, np.ones_like(xs)], 1) * np.sqrt(ns)[:, None]
    a, c = np.linalg.lstsq(A, vs * np.sqrt(ns), rcond=None)[0]
    return max(a, 1e-6), max(c, 0.25), dict(x=xs.tolist(), var=vs.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max", type=int, default=0)
    g = ap.parse_args()
    insts = sorted(d for d in glob.glob(os.path.join(g.data, "Raw/train/Data/*")) if os.path.isdir(d))
    rows = []
    failed = []
    for d in insts[: g.max or None]:
      try:
          fs = sorted(glob.glob(os.path.join(d, "*.MAT")))
          get = lambda t: [f for f in fs if f"_{t}_RAW_" in f]
          if not (get("NOISY") and get("GT") and get("METADATA")):
              continue                                                        # not downloaded yet
          meta = scipy.io.loadmat(get("METADATA")[0])
          B, W = float(meta["BlackLevel"].ravel()[0]), int(round(float(meta["WhiteLevel"].ravel()[0])))
          cfa = str(meta["cfa_str"].ravel()[0]).lower()
          nz = scipy.io.loadmat(get("NOISY")[0])["data"].astype(np.float64) * (W - B) + B
          gt = scipy.io.loadmat(get("GT")[0])["data"].astype(np.float64) * (W - B) + B
          y_full = np.clip(np.rint(nz), 0, W).astype(np.int64); nonint = float(np.abs(nz - np.rint(nz)).max())
          Py, Pm = rggb(y_full, cfa), rggb(gt, cfa)
          cam = os.path.basename(d).split("_")[2]
          row = dict(inst=os.path.basename(d), camera=cam, black=B, white=W, cfa=cfa, nonint_max=nonint, planes=[], res={},
                     fit_fallback=False)
          ycrop = [centre(p) for p in Py]; mcrop = [centre(p) for p in Pm]
          fits = []
          for p in range(4):
              try:
                  af, cf, _ = noise_fit(Py[p], B, W)                 # the codec's fit, on the whole noisy plane
              except ValueError:                                     # no 8x8 block fully above black: SIDD is not clipped at black
                  af, cf, _ = noise_fit(Py[p], B, W, lo=float(Py[p].min()) + 1)   # same fallback as the NOD index
                  row["fit_fallback"] = True
              at, ct, tf = true_fit(Py[p].ravel().astype(float), Pm[p].ravel(), B, W)
              lvl = float(np.median(Pm[p] - B))
              sf, st = np.sqrt(af * max(lvl, 0) + cf), np.sqrt(at * max(lvl, 0) + ct)
              fits.append((af, cf, at, ct))
              yc, mc = ycrop[p].astype(float), mcrop[p]; ok = (ycrop[p] > 0) & (ycrop[p] < W)
              z = (yc - mc) / np.sqrt(at * np.maximum(mc - B, 0) + ct)                       # noise in true-sigma units
              zh = np.where(ok[:, 1:] & ok[:, :-1], 1, 0).astype(bool); zv = (ok[1:] & ok[:-1])
              rh = float(np.corrcoef(z[:, 1:][zh], z[:, :-1][zh])[0, 1]); rv = float(np.corrcoef(z[1:][zv], z[:-1][zv])[0, 1])
              zz = z[ok]; kurt = float(np.mean(zz ** 4) / np.mean(zz ** 2) ** 2)
              zt = zz[np.abs(zz) <= np.quantile(np.abs(zz), 0.999)]            # top 0.1 % of |z| trimmed (N1)
              kurt_trim = float(np.mean(zt ** 4) / np.mean(zt ** 2) ** 2)
              mk = lambda zs: (lambda t: np.searchsorted(zs, t, side="right") / len(zs))
              zs = np.sort(zz); ecdf = mk(zs)
              mo = mc[ok]; qe = np.quantile(mc.ravel(), [0.25, 0.5, 0.75])         # level strata on the crop's clean values
              st_id = np.searchsorted(qe, mo); strat = [mk(np.sort(zz[st_id == i])) for i in range(4)]
              fits[-1] = fits[-1] + (ecdf, qe, strat)
              row["planes"].append(dict(a_fit=af, c_fit=cf, a_true=at, c_true=ct, median_level=lvl, sigma_fit_over_true=sf / st,
                                        corr_h=rh, corr_v=rv, kurtosis=kurt, kurtosis_trim999=kurt_trim,
                                        var_z=float(zz.var()), mean_z=float(zz.mean()), clipped_frac=float(1 - ok.mean()), true_bins=tf))
          for k in KS:
              idx, lims = [], dict(lim_proxy=0.0, lim_true=0.0, ce_true=0.0, lim_emp=0.0, lim_emp_strat=0.0)
              for p in range(4):
                  af, cf, at, ct, ecdf, qe, strat = fits[p]; lut, _ = bins(k, af, cf, int(B), W)
                  y, mu = ycrop[p].ravel(), mcrop[p].ravel()
                  idx.append(lut[ycrop[p]])
                  yf = y.astype(float)
                  lims["lim_proxy"] += entropy(yf, np.sqrt(af * np.maximum(yf - B, 0) + cf), lut, W) / 4
                  st = np.sqrt(at * np.maximum(mu - B, 0) + ct)
                  lims["lim_true"] += entropy(mu, st, lut, W) / 4
                  lims["ce_true"] += cross_entropy(y, mu, st, lut, W) / 4
                  lims["lim_emp"] += entropy(mu, st, lut, W, ecdf) / 4         # measured noise law, no Gaussian assumption
                  sid = np.searchsorted(qe, mu)
                  lims["lim_emp_strat"] += sum(entropy(mu[sid == i], st[sid == i], lut, W, strat[i]) * (sid == i).sum()
                                               for i in range(4) if (sid == i).any()) / len(mu) / 4
              floor = code(tile(idx), "jpegxl") / (4 * CROP * CROP)
              row["res"][f"k{k}"] = dict(floor_bpp=floor, **lims)
          rows.append(row)
          r = row["res"]
          pl = row["planes"]
          print(row["inst"], cam, f"fit/true sigma {np.mean([q['sigma_fit_over_true'] for q in pl]):.2f}",
                f"corr h/v {np.mean([q['corr_h'] for q in pl]):.2f}/{np.mean([q['corr_v'] for q in pl]):.2f}",
                f"kurt {np.mean([q['kurtosis'] for q in pl]):.2f} clip {np.mean([q['clipped_frac'] for q in pl]):.3f}",
                {k: (round(v["floor_bpp"], 2), round(v["lim_proxy"], 2), round(v["lim_true"], 2), round(v["lim_emp"], 2))
                 for k, v in r.items()}, flush=True)
      except Exception as e:                                                 # recorded and reported, never silently dropped
        failed.append(dict(inst=os.path.basename(d), error=repr(e)[:200])); print("FAILED", failed[-1], flush=True)
    summ = {}
    for k in KS:
        f = np.array([r["res"][f"k{k}"]["floor_bpp"] for r in rows])
        s = {n: np.array([r["res"][f"k{k}"][n] for r in rows]) for n in ("lim_proxy", "lim_true", "ce_true", "lim_emp", "lim_emp_strat")}
        summ[f"k{k}"] = dict(floor=f.mean(), **{n: v.mean() for n, v in s.items()},
                             **{f"max_saving_{n}": 100 * (1 - v.mean() / f.mean()) for n, v in s.items()},
                             files_floor_below_lim_true=int((f < s["lim_true"]).sum()),
                             files_floor_below_lim_emp=int((f < s["lim_emp"]).sum()))
    ratio = [q["sigma_fit_over_true"] for r in rows for q in r["planes"]]
    out = dict(data=g.data, crop=CROP, n=len(rows), sigma_fit_over_true=dict(median=float(np.median(ratio)),
               p10=float(np.percentile(ratio, 10)), p90=float(np.percentile(ratio, 90))) if ratio else None, summary=summ, rows=rows, failed=failed,
               n_fit_fallback=sum(1 for r in rows if r['fit_fallback']),
               planes_check={q: dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)))
                             for q in ("var_z", "kurtosis", "kurtosis_trim999", "corr_h", "corr_v")
                             for v in [[pl[q] for r in rows for pl in r["planes"]]] if v})
    json.dump(out, open(g.out, "w"), indent=1)
    print("per-plane checks (median, p10, p90):", json.dumps(out["planes_check"]))
    print(f"failed {len(failed)}; codec fit needed the fallback in {out['n_fit_fallback']}")
    print(f"\n{len(rows)} instances; sigma_fit/sigma_true median {out['sigma_fit_over_true']}")
    for k in KS:
        z = summ[f"k{k}"]
        print(f"k={k:4.2f} floor {z['floor']:.3f} | limit proxy {z['lim_proxy']:.3f} ({z['max_saving_lim_proxy']:+.1f} %) | "
              f"true {z['lim_true']:.3f} ({z['max_saving_lim_true']:+.1f} %) | realised {z['ce_true']:.3f} "
              f"({z['max_saving_ce_true']:+.1f} %) | measured-noise limit {z['lim_emp']:.3f} ({z['max_saving_lim_emp']:+.1f} %), "
              f"stratified {z['lim_emp_strat']:.3f} ({z['max_saving_lim_emp_strat']:+.1f} %) | "
              f"floor below it in {z['files_floor_below_lim_emp']}/{len(rows)}")


if __name__ == "__main__":
    main()
