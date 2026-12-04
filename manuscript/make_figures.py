#!/usr/bin/env python3
"""Data figures of the paper-2 draft, drawn only from files on disk (project rule: no figure without the run behind it):
  fig_quantiser  noise fit of one validation file (meta.json) and the noise-shaped quantiser of rawcodec/bounds.py
  fig_dev_rates  development comparison on the validation crops (runs/*/eval_val), same rows as make_numbers.py
  fig_qualitative one validation crop: original, saved L1 reconstruction (runs/<L1>/eval_val/<stem>_l1.npy), errors in noise
                 units, the L2 index residual and the final error; the final reconstruction is rep_k[q_k(x)] by construction
  fig_cfa        CFA survey (evidence/cfa_survey_rawpixls.json)
The validation file shown is chosen by rule, not by eye: the file whose row-D saving at k = 0.5 is the median.

    ~/miniconda3/envs/openmmlab/bin/python manuscript/make_figures.py   ->  manuscript/figures/*.pdf, generated/figinfo.tex
"""
import json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from rawcodec.bounds import bins_starts, quantise  # noqa: E402

RUNS, EVID, FIG, GEN = (os.path.join(ROOT, "runs"), os.path.join(ROOT, "evidence"), os.path.join(HERE, "figures"),
                        os.path.join(HERE, "generated"))
DATA = "/media/PortableHDD/06_Datasets/rawpixls_cc0_packed"
KS = ("0.0", "0.25", "0.5", "1.0")
L1RUN = "l1_lin_l0.05_s0"
ROWS = [("A", "hyperprior L1 + JPEG XL residual", L1RUN, None),
        ("B", "checkerboard L1 + JPEG XL residual", "ckbd_l2.0_s0", None),
        ("C", "checkerboard L1 + learned residual, no context", "ckbd_l2.0_s0", "l2_on_ckbd_l2.0_s0_s0"),
        ("D", "hyperprior L1 + learned residual, spatial context", L1RUN, "l2sp_on_l1_lin_l0.05_s0_s0"),
        ("E", "as D, 50k steps", L1RUN, "l2sp_on_l1_lin_l0.05_s0_50k_s0"),
        ("F", "RAW-JointGAD L1 + learned residual", "jgcodec_l0.05_s0", "l2sp_on_jgcodec_l0.05_s0_s0"),
        ("H", "as D, fractional mean + mixture + noise input", L1RUN, "l2spf_on_l1_lin_l0.05_s0_s0"),
        ("I", "as H, 50k steps", L1RUN, "l2spf_on_l1_lin_l0.05_s0_50k_s0")]
COL = {"A": "#9e9e9e", "B": "#c98a3c", "C": "#b5524b", "D": "#2f6db5", "E": "#5aa36a", "F": "#7b4fa3", "H": "#d1495b", "I": "#8c2d3a"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
os.makedirs(FIG, exist_ok=True); os.makedirs(GEN, exist_ok=True)
info = []
mac = lambda n, v: info.append(f"\\newcommand{{\\{n}}}{{{v}}}")


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def rows_of(l1run, l2run):
    p = (os.path.join(RUNS, l2run, "eval_val", "l2_learned.json") if l2run
         else os.path.join(RUNS, l1run, "eval_val", "l2_summary.json"))
    d = jload(p)
    return d["rows"] if d else None


meta = json.load(open(os.path.join(DATA, "meta.json")))
sig = lambda x, nz, black: np.sqrt(nz["a"] * np.maximum(x - black, 0.0) + nz["b"])

# ---------------------------------------------------------------- the shown file (rule: median row-D saving at k = 0.5)
rowsD = rows_of(L1RUN, ROWS[3][3])
sav = sorted(((1 - r["res"]["k0.5"]["total_bpp"] / r["res"]["k0.5"]["floor_bpp"]), r["file"]) for r in rowsD)
STEM = sav[len(sav) // 2][1]; m = meta[STEM]
rD = next(r for r in rowsD if r["file"] == STEM)
mac("figStemMaker", m["maker"]); mac("figStemModel", m["model"].replace("_", "\\_"))
mac("figStemLone", f"{rD['l1_bpp']:.3f}")
for k, kn in (("0.0", "Zero"), ("0.25", "Quarter"), ("0.5", "Half"), ("1.0", "One")):
    mac(f"figStemTot{kn}", f"{rD['res']['k' + k]['total_bpp']:.2f}"); mac(f"figStemFloor{kn}", f"{rD['res']['k' + k]['floor_bpp']:.2f}")

# ---------------------------------------------------------------- fig_quantiser
black, white = m["black"], int(m["white"]); nz = m["noise"][1]          # plane G1
x = np.arange(int(black), white + 1)
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
ax[0].plot(x - black, sig(x, nz, black), color="k", lw=1.0, ls=(0, (3, 2)), zorder=5, label=r"$\sigma(x)$ (noise fit)")
for k, c in ((0.25, "#5aa36a"), (0.5, "#2f6db5"), (1.0, "#b5524b")):
    s, r = bins_starts(k, nz["a"], nz["b"], black, white)
    s = s[s >= black]; w = np.diff(np.append(s, white + 1))
    ax[0].step(s - black, w, where="post", color=c, lw=0.9, label=f"bin width, $k={k:g}$ ({len(s)} bins)")
ax[0].set_xlabel("code above black level (DN)"); ax[0].set_ylabel("DN"); ax[0].legend(frameon=False, loc="upper left")
ax[0].set_title("(a) noise and bin width, plane G1")
k = 1.0; s, r = bins_starts(k, nz["a"], nz["b"], black, white)
err = r[quantise(x, s)] - x; env = k * sig(x, nz, black)
ax[1].fill_between(x - black, -env, env, color="#2f6db5", alpha=0.15, lw=0, label=r"$\pm k\,\sigma(x)$")
ax[1].plot(x - black, err, color="#2f6db5", lw=0.5, label=r"$\mathrm{rep}_k[q_k(x)] - x$")
ax[1].set_xlabel("code above black level (DN)"); ax[1].set_ylabel("error (DN)")
ax[1].set_title(f"(b) reconstruction error of every code, $k={k:g}$"); ax[1].legend(frameon=False, loc="upper left")
assert np.all(np.abs(err) <= env + 1e-9), "bound violated"
fig.savefig(os.path.join(FIG, "fig_quantiser.pdf")); plt.close(fig)
mac("figQuantCodes", f"{white - int(black) + 1:,}".replace(",", "{,}"))

# ---------------------------------------------------------------- fig_dev_rates
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw=dict(width_ratios=[1.15, 1]))
present = [(t, lab, rows_of(l1, l2)) for t, lab, l1, l2 in ROWS]
present = [p for p in present if p[2]]
wbar = 0.8 / len(present)
for i, (t, lab, rr) in enumerate(present):
    s = [100 * (1 - np.mean([r["res"]["k" + k]["total_bpp"] for r in rr]) / np.mean([r["res"]["k" + k]["floor_bpp"] for r in rr]))
         for k in KS]
    ax[0].bar(np.arange(4) + (i - (len(present) - 1) / 2) * wbar, s, wbar, color=COL[t], label=f"{t}: {lab}")
ax[0].axhline(0, color="k", lw=0.8); ax[0].axhline(15, color="k", lw=0.6, ls="--")
ax[0].text(3.45, 15.8, "gate G1", fontsize=7, ha="right")
ax[0].set_xticks(range(4), [f"$k={float(k):g}$" for k in KS]); ax[0].set_ylabel("saving vs floor (%)")
ax[0].set_title("(a) mean rate saving against the floor")
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0))
ax[0].set_ylim(min(-50, ax[0].get_ylim()[0]), 20)
per = [[100 * (1 - r["res"]["k" + k]["total_bpp"] / r["res"]["k" + k]["floor_bpp"]) for r in rowsD] for k in KS]
ax[1].boxplot(per, positions=range(4), widths=0.5, showfliers=False, medianprops=dict(color="#2f6db5"))
rng = np.random.default_rng(0)
for j, v in enumerate(per):
    ax[1].scatter(j + rng.uniform(-0.18, 0.18, len(v)), v, s=4, color="#2f6db5", alpha=0.6, lw=0)
    ax[1].text(j, max(v) + 1.5, f"{sum(1 for e in v if e > 0)}/{len(v)}", ha="center", fontsize=6.5)
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set_xticks(range(4), [f"$k={float(k):g}$" for k in KS]); ax[1].set_ylabel("saving vs floor (%)")
ax[1].set_title("(b) row D per file (files below the floor)")
fig.savefig(os.path.join(FIG, "fig_dev_rates.pdf")); plt.close(fig)

# ---------------------------------------------------------------- fig_qualitative (plane G1 of the shown crop)
P = np.load(os.path.join(DATA, m["crops"][0])).astype(np.float64)
XH = np.load(os.path.join(RUNS, L1RUN, "eval_val", f"{STEM}_l1.npy")).astype(np.float64)
p = 1; xg, xh = P[p], XH[p]; sg = sig(xg, m["noise"][p], black)
disp = lambda v: np.clip((v - black) / max(np.percentile(xg - black, 99.5), 1), 0, 1) ** (1 / 2.2)
k = 0.5; s, r = bins_starts(k, m["noise"][p]["a"], m["noise"][p]["b"], black, white)
d = quantise(xg.astype(np.int64), s) - quantise(np.clip(xh, 0, white).astype(np.int64), s)
fin = r[quantise(xg.astype(np.int64), s)] - xg
e1 = np.abs(xh - xg) / sg
Z = 96; y0 = (xg.shape[0] - Z) // 2; x0 = (xg.shape[1] - Z) // 2; win = (slice(y0, y0 + Z), slice(x0, x0 + Z))   # fixed centre window
fig, ax = plt.subplots(1, 5, figsize=(6.9, 1.85))
ims = [(disp(xg), "gray", (0, 1), "(a) original, G1"), (disp(xh), "gray", (0, 1), f"(b) L1 only ({rD['l1_bpp']:.3f} bpp)"),
       (e1, "magma", (0, 4), r"(c) $|\hat x_{L1}-x|/\sigma$"), (d, "RdBu_r", (-4, 4), r"(d) L2 residual $d$, $k{=}0.5$"),
       (fin / (k * sg), "RdBu_r", (-1, 1), r"(e) final error$/k\sigma$")]
for a, (im, cm, (lo, hi), t) in zip(ax, ims):
    h = a.imshow(im[win], cmap=cm, vmin=lo, vmax=hi, interpolation="nearest"); a.set_title(t, fontsize=7); a.axis("off")
    if cm != "gray":
        cb = fig.colorbar(h, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6)
assert np.all(np.abs(fin) <= k * sg + 1e-9)
fig.savefig(os.path.join(FIG, "fig_qualitative.pdf"), dpi=300); plt.close(fig)
mac("figZoom", Z); mac("figCrop", xg.shape[0]); mac("figEoneMedian", f"{np.median(e1):.1f}"); mac("figDzero", f"{100 * np.mean(d == 0):.0f}")
mac("figDsmall", f"{100 * np.mean(np.abs(d) <= 1):.0f}")

# ---------------------------------------------------------------- fig_cfa
cfa = json.load(open(os.path.join(EVID, "cfa_survey_rawpixls.json")))["rows"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.1))
bins = np.linspace(-0.2, 1, 37)
for key, lab, c in (("G1G2", "G1--G2", "#5aa36a"), ("RG1", "R--G1", "#b5524b"), ("BG1", "B--G1", "#2f6db5")):
    v = [rr["corr_hp"][key] for rr in cfa if rr["corr_hp"].get(key) is not None]
    ax[0].hist(v, bins, histtype="step", color=c, lw=1.1, label=f"{lab.replace('--', '–')} (median {np.median(v):.2f})")
ax[0].set_xlabel("high-pass correlation between planes"); ax[0].set_ylabel("files"); ax[0].legend(frameon=False)
ax[0].set_title(f"(a) cross-plane structure, {len(cfa)} files")
v = [rr["code_density_G"] for rr in cfa]
ax[1].hist(v, np.linspace(0, 1, 26), color="#9e9e9e"); ax[1].axvline(0.5, color="k", ls="--", lw=0.8)
ax[1].set_xlabel("fraction of codes used in the G range"); ax[1].set_ylabel("files")
ax[1].set_title(f"(b) code density ({sum(1 for e in v if e < 0.5)} files below 0.5)")
fig.savefig(os.path.join(FIG, "fig_cfa.pdf")); plt.close(fig)

# ---------------------------------------------------------------- fig_noise_limit
nb = jload(os.path.join(EVID, "noise_bound_val.json")); bd = jload(os.path.join(RUNS, ROWS[3][3], "breakdown_val.json"))
if nb and bd:
    hi = [r for r in nb["rows"] if r["density"] >= 0.5]; rDm = {r["file"]: r for r in rowsD}
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
    mx = [nb["summary"]["density>=0.5"][f"k{float(k)}"]["max_saving_pct"] for k in KS]
    fl = [np.mean([r["res"]["k" + k]["floor_bpp"] for r in hi]) for k in KS]
    dD = [100 * (1 - np.mean([rDm[r["file"]]["res"]["k" + k]["total_bpp"] for r in hi]) / f) for k, f in zip(KS, fl)]
    xx = np.arange(4)
    ax[0].bar(xx - 0.18, mx, 0.36, color="#d9d9d9", edgecolor="k", lw=0.5, label="noise limit (any coder)")
    ax[0].bar(xx + 0.18, dD, 0.36, color=COL["D"], label="row D (learned L2)")
    ax[0].axhline(0, color="k", lw=0.8); ax[0].axhline(15, color="k", lw=0.6, ls="--"); ax[0].text(1.5, 15.8, "former gate G1", fontsize=6.5, ha="center")
    ax[0].set_xticks(xx, [f"$k={float(k):g}$" for k in KS]); ax[0].set_ylabel("saving vs floor (%)"); ax[0].set_ylim(-12, 20)
    ax[0].set_title(f"(a) largest possible saving, {len(hi)} files"); ax[0].legend(frameon=False, loc="lower left", fontsize=6.5)
    for k, c in zip(KS, ("#9e9e9e", "#5aa36a", "#2f6db5", "#b5524b")):
        r = bd["res"][f"k{k}"]
        rel = [100 * (1 - np.mean([r["bits_per_pixel"][i][s_] for i in range(4)]) / np.mean([r["h0"][i][s_] for i in range(4)]))
               for s_ in range(4)]
        ax[1].plot([1, 2, 3, 4], rel, "o-", color=c, ms=3, lw=1, label=f"$k={float(k):g}$")
    ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xticks([1, 2, 3, 4]); ax[1].set_xlabel("pass within the plane")
    ax[1].set_ylabel("saving vs no-context entropy (%)"); ax[1].set_title("(b) what in-plane context buys (row D)")
    ax[1].legend(frameon=False, ncol=2)
    fig.savefig(os.path.join(FIG, "fig_noise_limit.pdf")); plt.close(fig)

open(os.path.join(GEN, "figinfo.tex"), "w").write("% generated by manuscript/make_figures.py -- do not edit\n" + "\n".join(info) + "\n")
print("figures:", sorted(os.listdir(FIG)), "| shown file:", STEM)
