#!/usr/bin/env python3
"""Every number of the paper-2 draft, written as LaTeX macros from the evidence files and run outputs (project rule: no number
enters the text by hand). A value whose run has not finished becomes \\TODO{...}. Development numbers (raw.pixls.us
validation crops) are labelled as such in the text; the test split is not touched until the design is frozen.

    python3 manuscript/make_numbers.py      ->  manuscript/generated/numbers.tex, manuscript/generated/tab_dev.tex
"""
import json, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
EVID, RUNS, GEN = os.path.join(ROOT, "evidence"), os.path.join(ROOT, "runs"), os.path.join(HERE, "generated")
PACKED = "/media/PortableHDD/06_Datasets/rawpixls_cc0_packed/meta.json"
KS = ("0.0", "0.25", "0.5", "1.0"); KN = {"0.0": "Zero", "0.25": "Quarter", "0.5": "Half", "1.0": "One"}
out = []
mac = lambda n, v: out.append(f"\\newcommand{{\\{n}}}{{{v}}}")
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"
todo = lambda what: f"\\TODO{{{what}}}"


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


# ---------- development data (raw.pixls.us, CC0)
meta = jload(PACKED)
if meta:
    sp = {s: sum(1 for v in meta.values() if v["split"] == s) for s in ("train", "val", "test")}
    mac("nFilesDev", len(meta)); mac("nTrainDev", sp["train"]); mac("nValDev", sp["val"]); mac("nTestDev", sp["test"])
    mac("nModelsDev", len({v["model"] for v in meta.values()})); mac("nMakersDev", len({v["maker"] for v in meta.values()}))

# ---------- CFA survey (descriptive)
cfa = jload(os.path.join(EVID, "cfa_survey_rawpixls.json"))
if cfa:
    rows = cfa["rows"]; mac("nSurvey", len(rows)); mac("nSurveySkipped", len(cfa["skipped"]))
    for key, name in (("G1G2", "corrHpGG"), ("RG1", "corrHpRG"), ("BG1", "corrHpBG")):
        mac(name, f2(statistics.median(r["corr_hp"][key] for r in rows if r["corr_hp"].get(key) is not None)))
    mac("nLowDensity", sum(1 for r in rows if r["code_density_G"] < 0.5))

# ---------- floor check (raw.pixls.us sample, real bitstreams, bound asserted)
fc = jload(os.path.join(EVID, "floor_check_rawpixls.json"))
if fc:
    mac("nFloorFiles", len(fc))
    mean = lambda vals: sum(vals) / len(vals)
    mac("rawStoredBpp", f2(mean([r["nef_bpp"] for r in fc])))
    for codec, cn in (("jpegxl", "Jxl"), ("jpegls", "Jls"), ("png", "Png")):
        mac(f"stored{cn}", f2(mean([r["res"][f"stored_{codec}"] for r in fc if f"stored_{codec}" in r["res"]])))
        for k in ("0.25", "0.5", "1.0"):
            v = [r["res"][f"k{k}_{codec}"] for r in fc if f"k{k}_{codec}" in r["res"]]
            mac(f"floor{cn}{KN[k]}", f2(mean(v)) if v else todo("floor"))

# ---------- development comparison on the val crops (L1 + L2 vs the floor), real bitstreams
def summary(run_dir, learned=None):
    """per k: mean floor, mean total; from eval_l2 (JPEG XL L2) or eval_l2_learned (learned L2)."""
    if learned:
        d = jload(os.path.join(RUNS, learned, "eval_val", "l2_learned.json"))
        key = "total_bpp"
    else:
        d = jload(os.path.join(RUNS, run_dir, "eval_val", "l2_summary.json"))
        key = "total_bpp"
    if not d:
        return None
    res = {}
    for k in KS:
        rr = [r["res"][f"k{k}"] for r in d["rows"]]
        if "floor_bpp" not in rr[0]:
            return None
        fl = sum(r["floor_bpp"] for r in rr) / len(rr); tot = sum(r[key] for r in rr) / len(rr)
        below = sum(1 for r in rr if r[key] < r["floor_bpp"])
        res[k] = (fl, tot, 100 * (1 - tot / fl), below, len(rr))
    l1 = sum(r["l1_bpp"] for r in d["rows"]) / len(d["rows"])
    return res, l1


ROWS = [("A", "L1 hyperprior ($\\lambda{=}0.05$) + JPEG XL residual", "l1_lin_l0.05_s0", None),
        ("B", "L1 checkerboard ($\\lambda{=}2$) + JPEG XL residual", "ckbd_l2.0_s0", None),
        ("C", "L1 checkerboard ($\\lambda{=}2$) + learned residual, no spatial context", "ckbd_l2.0_s0", "l2_on_ckbd_l2.0_s0_s0"),
        ("D", "L1 hyperprior ($\\lambda{=}0.05$) + learned residual, spatial context (20k)", "l1_lin_l0.05_s0", "l2sp_on_l1_lin_l0.05_s0_s0"),
        ("E", "L1 hyperprior ($\\lambda{=}0.05$) + learned residual, spatial context (50k)", "l1_lin_l0.05_s0", "l2sp_on_l1_lin_l0.05_s0_50k_s0"),
        ("F", "RAW-JointGAD codec L1 (stage 1) + learned residual, spatial context", "jgcodec_l0.05_s0", "l2sp_on_jgcodec_l0.05_s0_s0"),
        ("G", "Control: no L1, learned residual alone, spatial context (20k)", "l1_lin_l0.05_s0", "l2sp_nol1_r2_s0"),
        ("H", "L1 hyperprior ($\\lambda{=}0.05$) + learned residual, fractional mean, mixture, noise input (20k)", "l1_lin_l0.05_s0",
         "l2spf_on_l1_lin_l0.05_s0_s0"),
        ("I", "as H, 50k steps", "l1_lin_l0.05_s0", "l2spf_on_l1_lin_l0.05_s0_50k_s0"),
        ("J", "RAW-JointGAD codec L1 (stage 1) + row H's residual coder (20k)", "jgcodec_l0.05_s0", "l2spf_on_jgcodec_l0.05_s0_s0"),
        ("K", "row I as a device-independent integer codec (integer L1 decoder and L2 parameters)", "l1_lin_l0.05_s0",
         "int_l2spf_on_l1_lin_l0.05_s0_50k_s0")]
floor = None; lines = []
for tag, label, l1run, l2run in ROWS:
    s = summary(l1run, l2run)
    if s and floor is None:
        floor = {k: s[0][k][0] for k in KS}; nval = s[0]["0.0"][4]
    if s:
        res, l1 = s
        cells = " & ".join(f"{res[k][1]:.2f} ({res[k][2]:+.1f})" for k in KS)
        lines.append(f"{tag} & {label} & {l1:.3f} & {cells} \\\\")
        for k in KS:
            mac(f"dev{tag}{KN[k]}", f2(res[k][1])); mac(f"dev{tag}{KN[k]}Save", f"{res[k][2]:+.1f}")
        mac(f"dev{tag}Lone", f3(l1))
    else:
        lines.append(f"{tag} & {label} & \\multicolumn{{5}}{{c}}{{{todo('run not finished')}}} \\\\")
        for k in KS:
            mac(f"dev{tag}{KN[k]}", todo(f"row {tag}")); mac(f"dev{tag}{KN[k]}Save", todo(f"row {tag}"))
        mac(f"dev{tag}Lone", todo(f"row {tag}"))
if floor:
    for k in KS:
        mac(f"devFloor{KN[k]}", f2(floor[k]))
    mac("nValCrops", nval)


# ---------- statistics for the learned rows (supervisor review, 4 Dec): savings against the floor and against simulcast
# (simulcast = the same L1 stream sent beside the floor, i.e. floor + L1 per file); ratio of means over files with a paired
# bootstrap 95 % interval (10,000 resamples of files, seed 0); per-file win counts; all files and the dense files (density >= 0.5)
import random
def boot(tot, ref, B=10000, seed=0):
    rng = random.Random(seed); n = len(tot); pt = 100 * (1 - sum(tot) / sum(ref)); vals = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(100 * (1 - sum(tot[i] for i in idx) / sum(ref[i] for i in idx)))
    vals.sort(); return pt, vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


STAT_ROWS = [("D", "l2sp_on_l1_lin_l0.05_s0_s0"), ("E", "l2sp_on_l1_lin_l0.05_s0_50k_s0"), ("F", "l2sp_on_jgcodec_l0.05_s0_s0"),
             ("G", "l2sp_nol1_r2_s0"), ("H", "l2spf_on_l1_lin_l0.05_s0_s0"),
             ("I", "l2spf_on_l1_lin_l0.05_s0_50k_s0"), ("J", "l2spf_on_jgcodec_l0.05_s0_s0"),
             ("K", "int_l2spf_on_l1_lin_l0.05_s0_50k_s0")]
stat_lines = []
for tag, run in STAT_ROWS:
    d = jload(os.path.join(RUNS, run, "eval_val", "l2_learned.json"))
    if not d:
        stat_lines.append(f"{tag} & & \\multicolumn{{6}}{{c}}{{{todo('run not finished')}}} \\\\"); continue
    cells = []
    for sub, sel in (("", d["rows"]), ("Dense", [r for r in d["rows"] if r["density"] >= 0.5])):
        if not sub:
            mac(f"st{tag}N", len(sel))
        else:
            mac(f"st{tag}NDense", len(sel))
        for k in KS:
            tot = [r["res"][f"k{k}"]["total_bpp"] for r in sel]; fl = [r["res"][f"k{k}"]["floor_bpp"] for r in sel]
            sim = [r["res"][f"k{k}"]["floor_bpp"] + r["l1_bpp"] for r in sel]
            l2 = [r["res"][f"k{k}"]["l2_bpp"] for r in sel]
            for ref, rn in ((fl, "Floor"), (sim, "Sim")):
                pt, lo, hi = boot(tot, ref); w = sum(1 for a, b in zip(tot, ref) if a < b)
                base = f"st{tag}{sub}{KN[k]}{rn}"
                mac(base, f"{pt:+.1f}"); mac(base + "Lo", f"{lo:+.1f}"); mac(base + "Hi", f"{hi:+.1f}"); mac(base + "Wins", w)
                if not sub:
                    cells.append((k, f"{pt:+.1f} & [{lo:+.1f}, {hi:+.1f}] & {w}/{len(sel)}"))
            mac(f"st{tag}{sub}{KN[k]}LtwoOnly", f2(sum(l2) / len(l2)))
    # cells: per k, floor then simulcast
    for i in range(0, len(cells), 2):
        k = cells[i][0]; kk = {"0.0": "0", "1.0": "1"}.get(k, k)
        stat_lines.append(f"{tag if i == 0 else ''} & {kk} & {cells[i][1]} & {cells[i + 1][1]} \\\\")
    stat_lines.append("\\addlinespace")
# ---------- does L1 help L2? row D (L1 + learned L2) against row G (learned L2 alone), paired over the same files: the gap in
# points of the floor's mean rate, bootstrap 95 % interval (10,000 resamples of files, seed 0), and files where D < G
# also row H against row D (decision rule 2: adopt H if it beats D at >= 3 of 4 k with intervals excluding 0): gapHD* > 0 = H better
for pre, run_a, run_b in (("gapDG", "l2sp_on_l1_lin_l0.05_s0_s0", "l2sp_nol1_r2_s0"),
                          ("gapHD", "l2spf_on_l1_lin_l0.05_s0_s0", "l2sp_on_l1_lin_l0.05_s0_s0"),
                          ("gapIE", "l2spf_on_l1_lin_l0.05_s0_50k_s0", "l2sp_on_l1_lin_l0.05_s0_50k_s0")):
  dD = jload(os.path.join(RUNS, run_a, "eval_val", "l2_learned.json"))
  dG = jload(os.path.join(RUNS, run_b, "eval_val", "l2_learned.json"))
  for k in KS:
    base = f"{pre}{KN[k]}"
    if not (dD and dG):
        for x in ("", "Lo", "Hi", "Wins"):
            mac(base + x, todo(f"{run_a} vs {run_b}"))
        continue
    A = {r["file"]: r for r in dD["rows"]}; Bg = {r["file"]: r for r in dG["rows"]}; fs = sorted(set(A) & set(Bg))
    d = [A[f]["res"][f"k{k}"]["total_bpp"] for f in fs]; g = [Bg[f]["res"][f"k{k}"]["total_bpp"] for f in fs]
    fl = [A[f]["res"][f"k{k}"]["floor_bpp"] for f in fs]
    gap = lambda ix: 100 * (sum(g[i] for i in ix) - sum(d[i] for i in ix)) / sum(fl[i] for i in ix)
    rng = random.Random(0); n = len(fs); vals = sorted(gap([rng.randrange(n) for _ in range(n)]) for _ in range(10000))
    mac(base, f"{gap(range(n)):.1f}"); mac(base + "Lo", f"{vals[250]:.1f}"); mac(base + "Hi", f"{vals[9749]:.1f}")
    mac(base + "Wins", f"{sum(1 for a, b in zip(d, g) if a < b)}/{n}")


# ---------- M0, per-file mode switch: the encoder sends whichever of (L1 + learned L2), (L1 + JPEG XL residual) or simulcast
# (floor + L1) is smallest for the file, plus a 1-byte mode flag charged over the file's sensor pixels (crop shape from the
# packed .npy header). Measured bitstreams of each row; savings against the floor and against simulcast, paired bootstrap as above.
def npix(stem):
    try:
        import numpy as np
        m = jload(PACKED)[stem]; sh = np.load(os.path.join(os.path.dirname(PACKED), m["crops"][0]), mmap_mode="r").shape
        return sh[0] * sh[1] * sh[2]                                  # packed planes x H x W = sensor pixels
    except Exception:
        return None
for tag, run in (("E", "l2sp_on_l1_lin_l0.05_s0_50k_s0"), ("H", "l2spf_on_l1_lin_l0.05_s0_s0"),
                  ("I", "l2spf_on_l1_lin_l0.05_s0_50k_s0"), ("K", "int_l2spf_on_l1_lin_l0.05_s0_50k_s0")):
    d = jload(os.path.join(RUNS, run, "eval_val", "l2_learned.json"))
    for k in KS:
        base = f"swM{tag}{KN[k]}"
        if not d:
            for x in ("Floor", "FloorLo", "FloorHi", "Sim", "SimLo", "SimHi", "NLearned"):
                mac(base + x, todo(f"row {tag}"))
            continue
        tot, fl, sim, nl = [], [], [], 0
        for r in d["rows"]:
            q = r["res"][f"k{k}"]; n = npix(r["file"]); flag = 8.0 / n if n else 8.0 / 1e6
            opts = [q["total_bpp"], q["l2_jxl_total_bpp"], q["floor_bpp"] + r["l1_bpp"]]
            tot.append(min(opts) + flag); fl.append(q["floor_bpp"]); sim.append(opts[2]); nl += opts.index(min(opts)) == 0
        for ref, rn in ((fl, "Floor"), (sim, "Sim")):
            pt, lo, hi = boot(tot, ref)
            mac(base + rn, f"{pt:+.1f}"); mac(base + rn + "Lo", f"{lo:+.1f}"); mac(base + rn + "Hi", f"{hi:+.1f}")
        mac(base + "NLearned", f"{nl}/{len(tot)}")


# ---------- entropy-model screening of the task layer (rawcodec/screen_entropy.py): frozen JointGAD front, identical integer
# symbols, rate-only training, val estimates (ranking only). Macros scr<Variant><Budget> in bpp, scr<Variant>Passes.
VN = {"hyper": "Hyper", "ckbd": "Ckbd", "charm": "Charm", "charm_attn": "CharmAttn", "ar": "Ar"}
for v, vn in VN.items():
    for suf, bn in (("_s0", "Tenk"), ("_60k_s0", "Sixtyk")):
        d = jload(os.path.join(RUNS, f"screen_{v}{suf}", "screen.json"))
        not_run = suf == "_60k_s0" and v in ("hyper", "charm_attn")      # left out of the 60k check by design (PLAN.md, 5 Dec)
        mac(f"scr{vn}{bn}", f3(d["final"]["val_bpp"]) if d else ("---" if not_run else todo(f"screen {v}{suf}")))
        if d and suf == "_s0":
            mac(f"scr{vn}Passes", f"{d['seq_steps_24mp']:,}".replace(",", "{,}"))
c60, h60, a60 = (jload(os.path.join(RUNS, f"screen_{v}_60k_s0", "screen.json")) for v in ("ckbd", "charm", "ar"))
if c60 and h60 and a60:
    c, h, a = (x["final"]["val_bpp"] for x in (c60, h60, a60))
    mac("scrCharmVsCkbd", f"{100 * (1 - h / c):.1f}"); mac("scrArVsCkbd", f"{100 * (1 - a / c):.1f}")
    mac("scrCharmGapToAr", f"{100 * (h / a - 1):.1f}")


# ---------- noise limit (tools/noise_bound.py) and where the L2 bits go (tools/l2_breakdown.py), validation crops
nb = jload(os.path.join(EVID, "noise_bound_val.json"))
if nb:
    dense = nb["summary"]["density>=0.5"]; mac("nbDense", dense["n"]); mac("nbAll", nb["summary"]["all"]["n"])
    rD = {r["file"]: r for r in (jload(os.path.join(RUNS, "l2sp_on_l1_lin_l0.05_s0_s0", "eval_val", "l2_learned.json")) or {"rows": []})["rows"]}
    hi = [r for r in nb["rows"] if r["density"] >= 0.5]
    for k in KS:
        z = dense[f"k{k}"]; mac(f"nb{KN[k]}Bound", f2(z["bound"])); mac(f"nb{KN[k]}Floor", f2(z["floor"]))
        mac(f"nb{KN[k]}Max", f"{z['max_saving_pct']:+.1f}")
        mac(f"nb{KN[k]}FloorBelow", sum(1 for r in hi if r["res"][f"k{k}"]["floor_bpp"] < r["res"][f"k{k}"]["bound_bpp"]))
        if rD:
            t = sum(rD[r["file"]]["res"][f"k{k}"]["total_bpp"] for r in hi) / len(hi)
            sv = 100 * (1 - t / z["floor"]); mac(f"nb{KN[k]}RowD", f"{sv:+.1f}")
            mac(f"nb{KN[k]}Capture", f"{100 * sv / z['max_saving_pct']:.0f}" if sv > 0 else "0")
            mac(f"nb{KN[k]}RowDBelow", sum(1 for r in hi if rD[r["file"]]["res"][f"k{k}"]["total_bpp"] < r["res"][f"k{k}"]["bound_bpp"]))
    rI = {r["file"]: r for r in (jload(os.path.join(RUNS, "l2spf_on_l1_lin_l0.05_s0_50k_s0", "eval_val", "l2_learned.json")) or {"rows": []})["rows"]}
    for k in KS:                                                      # row I (adopted L2) against the same limit, same dense files
        z = dense[f"k{k}"]
        if rI:
            t = sum(rI[r["file"]]["res"][f"k{k}"]["total_bpp"] for r in hi) / len(hi); sv = 100 * (1 - t / z["floor"])
            mac(f"nb{KN[k]}RowI", f"{sv:+.1f}"); mac(f"nb{KN[k]}CaptureI", f"{100 * sv / z['max_saving_pct']:.0f}" if sv > 0 else "0")
        else:
            mac(f"nb{KN[k]}RowI", todo("row I")); mac(f"nb{KN[k]}CaptureI", todo("row I"))
# ---------- noise limit against a clean reference: SIDD-CC RAW (tools/noise_sidd.py, all complete scenes, 512 x 512 centre crop
# per plane). Savings vs the floor: proxy = the method of Table tab:limit (fitted sigma, observed code as mean), gauss = clean mean
# and true sigma, Gaussian, emp = clean mean, true sigma and the measured noise law (the reference limit).
sd = jload(os.path.join(EVID, "noise_sidd.json"))
if sd:
    mac("siddN", sd["n"]); mac("siddFallback", sd.get("n_fit_fallback", 0)); mac("siddFailed", len(sd.get("failed", [])))
    mac("siddCams", len({r["camera"] for r in sd["rows"]}))
    q = sd["sigma_fit_over_true"]; mac("siddSigRatio", f2(q["median"])); mac("siddSigRatioLo", f2(q["p10"])); mac("siddSigRatioHi", f2(q["p90"]))
    for k in KS:
        z = sd["summary"][f"k{k}"]
        for n, m in (("lim_proxy", "Proxy"), ("lim_true", "Gauss"), ("lim_emp", "Emp"), ("ce_true", "Real")):
            mac(f"sidd{KN[k]}{m}", f"{z['max_saving_' + n]:+.1f}")
        mac(f"sidd{KN[k]}Over", f"{z['max_saving_lim_proxy'] - z['max_saving_lim_emp']:.1f}")
        mac(f"sidd{KN[k]}FloorBelow", z["files_floor_below_lim_emp"])
        if "max_saving_lim_emp_strat" in z:                       # level-stratified measured law (review v1.2, N1)
            mac(f"sidd{KN[k]}Strat", f"{z['max_saving_lim_emp_strat']:+.1f}")
            mac(f"sidd{KN[k]}OverStrat", f"{z['max_saving_lim_proxy'] - z['max_saving_lim_emp_strat']:.1f}")
    pc = sd.get("planes_check")
    if pc:                                                        # per-plane noise checks (review v1.2, N1)
        mac("siddVarZ", f2(pc["var_z"]["median"])); mac("siddVarZLo", f2(pc["var_z"]["p10"])); mac("siddVarZHi", f2(pc["var_z"]["p90"]))
        mac("siddKurt", f2(pc["kurtosis"]["median"])); mac("siddKurtHi", f2(pc["kurtosis"]["p90"]))
        mac("siddKurtTrim", f2(pc["kurtosis_trim999"]["median"]))
        mac("siddCorr", f2(max(pc["corr_h"]["median"], pc["corr_v"]["median"])))
        import statistics
        vz = {}
        for r in sd["rows"]:
            vz.setdefault(r["camera"], []).extend(pl["var_z"] for pl in r["planes"])
        lowcam = min(vz, key=lambda c: statistics.median(vz[c]))
        mac("siddLowCam", lowcam); mac("siddLowCamVarZ", f2(statistics.median(vz[lowcam]))); mac("siddLowCamN", len(vz[lowcam]) // 4)
else:
    for n in ("siddN", "siddFallback", "siddFailed", "siddCams", "siddSigRatio", "siddSigRatioLo", "siddSigRatioHi"):
        mac(n, todo("SIDD"))
# ---------- cross-device decoding (review v1.2, N6; tools/cross_device.py, tools/cross_device_fp64.py): GPU-written streams decoded
# on the CPU of the same machine; share of wrong L1 pixels and wrong L2 symbols (range over files and k), and the float64 follow-up
xd = jload(os.path.join(EVID, "cross_device.json"))
if xd:
    l1 = [r["l1"]["frac_px_differ"] for r in xd["rows"] if not r["l1"].get("raised")]
    l2 = [v[d]["frac_wrong"] for r in xd["rows"] for v in r["l2"].values() for d in ("cuda_to_cpu", "cpu_to_cuda") if not v[d].get("raised")]
    mac("xdN", len(xd["rows"])); mac("xdLoneLo", f"{100 * min(l1):.0f}"); mac("xdLoneHi", f"{100 * max(l1):.0f}")
    mac("xdLtwoLo", f"{100 * min(l2):.0f}"); mac("xdLtwoHi", f"{100 * max(l2):.0f}")
    mac("xdRaised", sum(r["l1"].get("raised", False) for r in xd["rows"]) + sum(v[d].get("raised", False) for r in xd["rows"]
                                                                               for v in r["l2"].values() for d in ("cuda_to_cpu", "cpu_to_cuda")))
    mac("xdSelfOk", "all" if all(v["cuda_self_ok"] and v["cpu_self_ok"] for r in xd["rows"] for v in r["l2"].values()) else "not all")
xf = jload(os.path.join(EVID, "cross_device_fp64.json"))
if xf:
    mac("xdFpFail", xf["n_fail"]); mac("xdFpN", xf["n"])
# ---------- review v1.2, N4: row G read with the fair simulcast L1 + min(floor, G) and the two layering rules (tools/n4_rowg_rule.py)
n4 = jload(os.path.join(EVID, "n4_rowg_rule.json"))
if n4:
    for tag in ("F", "I", "J"):
        if tag not in n4["rows"]:
            continue
        for k in KS:
            e = n4["rows"][tag]["k"][k]
            for key, nm in (("rule_i_L2_vs_G", "RuleOne"), ("rule_ii_total_vs_G", "RuleTwo"), ("total_vs_fair_simulcast", "FairSim"),
                            ("M0_vs_fair_simulcast", "MFairSim")):
                if key in e:
                    x = e[key]; b = f"nf{tag}{KN[k]}{nm}"
                    mac(b, f"{x['gap']:+.1f}"); mac(b + "Lo", f"{x['lo']:+.1f}"); mac(b + "Hi", f"{x['hi']:+.1f}"); mac(b + "Wins", f"{x['wins']}/{x['n']}")
            mac(f"nf{tag}{KN[k]}GbelowFloor", e["files_G_below_floor"])
# ---------- review v1.2, N3: adaptive order-0 coder that pays for its histogram (tools/order0_adaptive.py), against the learned L2
ao = jload(os.path.join(EVID, "order0_adaptive_val.json")); n4b = jload(os.path.join(EVID, "n4_rowg_rule.json"))
if ao:
    for k in KS:
        r = ao["res"][f"k{k}"]
        mac(f"ao{KN[k]}All", f2(r["adaptive_all"])); mac(f"ao{KN[k]}GonePassOne", f2(r["adaptive"][0][0]))
        mac(f"ao{KN[k]}GonePassFour", f2(r["adaptive"][0][3]))
        if n4b:
            for tag in ("D", "I"):
                l2m = n4b["rows"][tag]["k"][k]["L2_mean"]
                mac(f"ao{KN[k]}Row{tag}Save", f"{100 * (1 - l2m / r['adaptive_all']):.1f}")
# ---------- classical noise-bound baselines on the same crops (tools/gat_baseline.py)
gb = jload(os.path.join(EVID, "gat_baseline_val.json"))
if gb:
    for k in KS:
        z = gb["summary"]["all"][f"k{k}"]
        mac(f"gbVst{KN[k]}", f2(z["jls_vst"]["mean"])); mac(f"gbVst{KN[k]}Save", f"{z['jls_vst']['saving_vs_floor_pct']:+.1f}")
        mac(f"gbConst{KN[k]}", f2(z["jls_const"]["mean"])); mac(f"gbConst{KN[k]}Save", f"{z['jls_const']['saving_vs_floor_pct']:+.1f}")
        for c, nm in (("jls_idx", "Idx"), ("jxl_vst", "JxlVst")):         # review v1.2, N8: coder vs quantiser share
            if c in z:
                mac(f"gb{nm}{KN[k]}", f2(z[c]["mean"])); mac(f"gb{nm}{KN[k]}Save", f"{z[c]['saving_vs_floor_pct']:+.1f}")
bd = jload(os.path.join(RUNS, "l2sp_on_l1_lin_l0.05_s0_s0", "breakdown_val.json"))
if bd:
    for k in KS:
        r = bd["res"][f"k{k}"]
        mac(f"bd{KN[k]}GonePassOne", f2(r["bits_per_pixel"][0][0])); mac(f"bd{KN[k]}GonePassFour", f2(r["bits_per_pixel"][0][3]))
        mac(f"bd{KN[k]}GoneHzero", f2(r["h0"][0][3]))
        p4 = sum(r["bits_per_pixel"][i][3] for i in range(4)); hz = sum(r["h0"][i][3] for i in range(4))
        mac(f"bd{KN[k]}PassFourVsH", f"{100 * (1 - p4 / hz):.0f}")

tab = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
       " & Bitstream & L1 & $k=0$ & $k=0.25$ & $k=0.5$ & $k=1$ \\\\", "\\midrule",
       "-- & Floor: noise-bounded indices + JPEG XL (no L1) & -- & " + (" & ".join(f"{floor[k]:.2f}" for k in KS) if floor else "\\multicolumn{4}{c}{--}") + " \\\\",
       *lines, "\\bottomrule", "\\end{tabular}"]
os.makedirs(GEN, exist_ok=True)
hdr = "% generated by manuscript/make_numbers.py from evidence/ and runs/ -- do not edit\n"
open(os.path.join(GEN, "numbers.tex"), "w").write(hdr + "\n".join(out) + "\n")
open(os.path.join(GEN, "tab_dev.tex"), "w").write(hdr + "\n".join(tab) + "\n")
stab = ["\\begin{tabular}{@{}lcrcrrcr@{}}", "\\toprule",
        "Row & $k$ & \\multicolumn{3}{c}{Against the floor} & \\multicolumn{3}{c}{Against simulcast} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}",
        " & & saving (\\%) & 95\\,\\% interval & wins & saving (\\%) & 95\\,\\% interval & wins \\\\", "\\midrule",
        *stat_lines, "\\bottomrule", "\\end{tabular}"]
open(os.path.join(GEN, "tab_dev_stats.tex"), "w").write(hdr + "\n".join(stab) + "\n")
print(f"{len(out)} macros; table rows: {len(lines)}")
