"""Real-bitstream evaluation of the DEVICE-INDEPENDENT codec (rawcodec/intnet.py; supervisor review v1.2, N6).

L1 = IntMSH (integer hyper-synthesis and synthesis, stored entropy tables) converted from a trained RawMSH; L2 = IntL2F converted from
a trained L2SpatialF. Per val file: the full packed crop is coded in 512 tiles for L1 (as eval_l1: strings + 4 bytes per tile) and
in 512 tiles for L2 (as eval_l2_learned: strings + 8 bytes per tile, + 64 bytes of side information), every stream decoded on the
same run and checked equal, the RAW rebuilt and every pixel checked within k sigma(x) (asserted). Cross-device decoding of these
streams is tested separately (tools/test_intnet_chain.py). For the mode switch M0, the JPEG XL residual on the INTEGER L1 is coded too.

Output (same format as eval_l2_learned, so make_numbers.py reads it): <out>/l2_learned.json; and <out>/../int_codec.pth, the converted
codec with every table, so another machine decodes with the same stored numbers (load with load_codec).

    python -m rawcodec.eval_int --l1 runs/l1_lin_l0.05_s0/last.pth --l2 runs/l2spf_on_l1_lin_l0.05_s0_50k_s0/last.pth \
        --data <packed> --floor runs/l1_lin_l0.05_s0/eval_val/l2_summary.json --out runs/int_l2spf_on_l1_lin_l0.05_s0_50k_s0/eval_val
"""
import argparse, json, os, sys

import numpy as np
import torch

from .intnet import FA, IntMSH, acc_ok, convert, side_inputs
from .l1_any import load_l1
from .l2f import ARCHS
from .model import pad32
from .train_l2 import KS, bins_starts

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from floor_check import tile  # noqa: E402

SIDE_BYTES = 64


def build(l1_path, l2_path):
    im1 = IntMSH(load_l1(l1_path, "cpu")[0])
    ck = torch.load(l2_path, map_location="cpu"); a = ck["args"]
    fl = ARCHS[a["arch"]](a["channels"], a["blocks"])
    fl.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith("cond.")}, strict=False)
    fl.eval(); fl.cond.update()
    return im1, convert(fl)


def save_codec(path, im1, im2, src):
    c = im2.cond
    torch.save(dict(l1=im1.state_dict(), l2=im2.state_dict(), l2_tables=(c.cdfs, c.lens, c.offs), fa=FA, src=src), path)


def load_codec(path, dev):
    """Rebuild from the float checkpoints named in the file, then overwrite EVERY parameter and table with the stored ones."""
    s = torch.load(path, map_location="cpu")
    assert s["fa"] == FA, f"codec saved with FA {s['fa']}, this build has FA {FA}"
    im1, im2 = build(*s["src"])
    im1.load_state_dict(s["l1"]); im2.load_state_dict(s["l2"])
    im2.cond.cdfs, im2.cond.lens, im2.cond.offs = s["l2_tables"]
    return im1.to_device(dev), im2.to(dev)


def jxl_bits(img):
    """JPEG XL lossless bits (imagecodecs lives in the paper2 venv, not in openmmlab: run there on a temporary .npy)."""
    import subprocess, tempfile
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.NamedTemporaryFile(suffix=".npy") as f:
        np.save(f.name, img.astype(np.uint16))
        out = subprocess.run([os.path.expanduser("~/venvs/paper2/bin/python"), "-I", os.path.join(root, "tools", "jxl_size.py"), f.name],
                             capture_output=True, text=True, check=True)
    return int(out.stdout.strip())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1", required=True); ap.add_argument("--l2", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--floor", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--split", default="val"); ap.add_argument("--max-files", type=int, default=0)
    g = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(g.out, exist_ok=True)
    im1, im2 = build(g.l1, g.l2)
    save_codec(os.path.join(os.path.dirname(g.out.rstrip("/")), "int_codec.pth"), im1, im2, (g.l1, g.l2))
    im1.to_device(dev); im2.to(dev)
    meta = json.load(open(os.path.join(g.data, "meta.json")))
    floor = {r["file"]: r["res"] for r in json.load(open(g.floor))["rows"]}
    stems = [s for s, m in sorted(meta.items()) if m["split"] == g.split][: g.max_files or None]
    rows = []
    for stem in stems:
        m = meta[stem]; black, white = float(m["black"]), float(m["white"])
        P = torch.from_numpy(np.load(os.path.join(g.data, m["crops"][0])).astype(np.float64))[None].to(dev)
        H, W = P.shape[-2:]; n = 4 * H * W; T = g.tile
        # ---- L1, integer decoder
        XH = torch.zeros_like(P); l1_bytes = 0
        x = ((P - black) / (white - black)).clamp(0, 1)
        for y0 in range(0, H, T):
            for x0 in range(0, W, T):
                tp, (h, w) = pad32(x[..., y0:y0 + T, x0:x0 + T].float())
                e = im1.compress(tp)
                l1_bytes += sum(len(s[0]) for s in e["strings"]) + 4
                XH[..., y0:y0 + h, x0:x0 + w] = im1.decompress(e["strings"], e["shape"], black, white)[..., :h, :w]
        row = dict(file=stem, density=m["density"], l1_bpp=8 * l1_bytes / n, res={})
        # ---- L2, integer coder, per k
        for k in KS:
            d, wd, qh = side_inputs(m, k, P, XH)
            xh, aux = im2.inputs(XH, black, white, m["noise"], wd)
            nbytes = SIDE_BYTES; dec = torch.zeros_like(d)
            for y0 in range(0, H, T):
                for x0 in range(0, W, T):
                    sl = (Ellipsis, slice(y0, y0 + T), slice(x0, x0 + T))
                    s = im2.compress(xh[sl], aux[sl], k, d[sl]); nbytes += sum(len(z) for z in s) + 8
                    dec[sl] = im2.decompress(s, xh[sl], aux[sl], k)
            assert torch.equal(dec, d), (stem, k)
            qs, ds = [], []
            for p in range(4):
                st, rp = bins_starts(k, m["noise"][p]["a"], m["noise"][p]["b"], m["black"], int(m["white"]))
                rec = torch.from_numpy(rp.astype(np.float64)).to(dev)[qh[0, p] + dec[0, p].long()]
                sig = torch.sqrt(m["noise"][p]["a"] * (P[0, p] - black).clamp_min(0) + m["noise"][p]["b"])
                assert int(((rec - P[0, p]).abs() > k * sig + 1e-6).sum()) == 0, (stem, k, p)
                qs.append((qh[0, p] + d[0, p].long()).cpu().numpy()); ds.append(d[0, p].long().cpu().numpy())
            D = tile(ds); off = int(-D.min())
            jxl_res = (jxl_bits(D + off) + 8 * SIDE_BYTES + 16) / n                  # JPEG XL residual on the integer L1 (for M0)
            l2bpp = 8 * nbytes / n
            row["res"][f"k{k}"] = dict(l2_bpp=l2bpp, total_bpp=row["l1_bpp"] + l2bpp, floor_bpp=floor[stem][f"k{k}"]["floor_bpp"],
                                       l2_jxl_total_bpp=row["l1_bpp"] + jxl_res)
        rows.append(row)
        print(stem, round(row["l1_bpp"], 4), {k: round(v["total_bpp"], 3) for k, v in row["res"].items()}, flush=True)
    mx, exact = acc_ok(); assert exact, f"a sum reached {mx}, not exact in float64"
    json.dump(dict(l1=g.l1, l2=g.l2, integer=True, fa=FA, max_sum=mx, rows=rows, produced_by="rawcodec/eval_int.py"),
              open(os.path.join(g.out, "l2_learned.json"), "w"), indent=1)
    for k in KS:
        t = np.mean([r["res"][f"k{k}"]["total_bpp"] for r in rows]); f = np.mean([r["res"][f"k{k}"]["floor_bpp"] for r in rows])
        print(f"k {k}: integer L1 + L2 {t:.3f}, floor {f:.3f}, saving {100 * (1 - t / f):+.1f} %")


if __name__ == "__main__":
    main()
