"""Supervisor review v1.2, N4: read row G (learned L2 alone, no L1) with the reviewer's rule, paired over the 46 val files.
  fair simulcast   = L1 + min(floor, G) per file (the best standalone RAW coder beside the task stream)
  rule (i)         layering beats learned simulcast if  L2|L1 < G
  rule (ii)        the task stream comes free     if  L1 + L2|L1 <= G
Each: mean gap in % of G's mean rate (positive = the layered row is better), bootstrap 95 % interval (10,000 resamples of files,
seed 0), files won. Rows: D, E (hyperprior L1), F (RAW-JointGAD stem L1, as the reviewer asks), H, I. Also I + M0 against the fair
simulcast. Output evidence/n4_rowg_rule.json.
"""
import json, os, random

RUNS = "runs"; G = "l2sp_nol1_r2_s0"; KS = ("0.0", "0.25", "0.5", "1.0")
ROWS = {"D": "l2sp_on_l1_lin_l0.05_s0_s0", "E": "l2sp_on_l1_lin_l0.05_s0_50k_s0", "F": "l2sp_on_jgcodec_l0.05_s0_s0",
        "H": "l2spf_on_l1_lin_l0.05_s0_s0", "I": "l2spf_on_l1_lin_l0.05_s0_50k_s0", "J": "l2spf_on_jgcodec_l0.05_s0_s0"}
PACKED = "/media/PortableHDD/06_Datasets/rawpixls_cc0_packed/meta.json"


def load(run):
    return {r["file"]: r for r in json.load(open(os.path.join(RUNS, run, "eval_val", "l2_learned.json")))["rows"]}


def npix(stem, meta):
    import numpy as np
    sh = np.load(os.path.join(os.path.dirname(PACKED), meta[stem]["crops"][0]), mmap_mode="r").shape
    return sh[0] * sh[1] * sh[2]


def stat(a, b):
    """a: layered row, b: reference; gap = (sum b - sum a) / sum b in %; positive = a smaller."""
    n = len(a); f = lambda ix: 100 * (sum(b[i] for i in ix) - sum(a[i] for i in ix)) / sum(b[i] for i in ix)
    rng = random.Random(0); v = sorted(f([rng.randrange(n) for _ in range(n)]) for _ in range(10000))
    return dict(gap=round(f(range(n)), 2), lo=round(v[250], 2), hi=round(v[9749], 2), wins=sum(x < y for x, y in zip(a, b)), n=n)


g = load(G); meta = json.load(open(PACKED)); out = dict(g_run=G, rows={}, produced_by="tools/n4_rowg_rule.py")
for tag, run in ROWS.items():
    if not os.path.exists(os.path.join(RUNS, run, "eval_val", "l2_learned.json")):
        print(tag, "not evaluated yet; skipped"); continue
    r = load(run); fs = sorted(set(r) & set(g)); res = {}
    for k in KS:
        q = lambda d, f, key: d[f]["res"][f"k{k}"][key]
        G_ = [q(g, f, "total_bpp") for f in fs]; FL = [q(r, f, "floor_bpp") for f in fs]; L1 = [r[f]["l1_bpp"] for f in fs]
        L2 = [q(r, f, "l2_bpp") for f in fs]; TOT = [q(r, f, "total_bpp") for f in fs]
        fair = [l + min(fl, gg) for l, fl, gg in zip(L1, FL, G_)]
        e = dict(G_mean=round(sum(G_) / len(G_), 4), floor_mean=round(sum(FL) / len(FL), 4), L1_mean=round(sum(L1) / len(L1), 4),
                 L2_mean=round(sum(L2) / len(L2), 4), total_mean=round(sum(TOT) / len(TOT), 4),
                 files_G_below_floor=sum(a < b for a, b in zip(G_, FL)),
                 rule_i_L2_vs_G=stat(L2, G_), rule_ii_total_vs_G=stat(TOT, G_), total_vs_fair_simulcast=stat(TOT, fair))
        if tag == "I":
            m0 = [min(TOT[i], q(r, f, "l2_jxl_total_bpp"), FL[i] + L1[i]) + 8.0 / npix(f, meta) for i, f in enumerate(fs)]
            e["M0_vs_fair_simulcast"] = stat(m0, fair)
        res[k] = e
    out["rows"][tag] = dict(run=run, k=res)
os.makedirs("evidence", exist_ok=True)
json.dump(out, open("evidence/n4_rowg_rule.json", "w"), indent=1)
for tag, d in out["rows"].items():
    for k, e in d["k"].items():
        s = lambda x: f"{x['gap']:+.1f} [{x['lo']:+.1f},{x['hi']:+.1f}] {x['wins']}/{x['n']}"
        print(tag, k, f"G {e['G_mean']:.3f} floor {e['floor_mean']:.3f} G<floor {e['files_G_below_floor']}",
              "| i:", s(e["rule_i_L2_vs_G"]), "| ii:", s(e["rule_ii_total_vs_G"]), "| fairsim:", s(e["total_vs_fair_simulcast"]),
              ("| M0 fairsim: " + s(e["M0_vs_fair_simulcast"])) if "M0_vs_fair_simulcast" in e else "")
