"""L1 evaluation with REAL bitstreams: every test file (full packed planes) is coded tile by tile with the port's rANS coder
(RawMSH.compress), decoded (decompress), and the decoded RAW is written for the L2 step (tools/eval_l2.py).

Bytes counted: every y and z string of every tile + 4 bytes per tile for the stream lengths. Bits per sensor pixel = 8 bytes / (4 H W).
Output: <out>/l1.json (per file: bytes, bpp, tiles) and <out>/<stem>_l1.npy (decoded RAW in DN, uint16, (4, H, W)).

    python -m rawcodec.eval_l1 --ckpt runs/<run>/last.pth --data <packed> --out runs/<run>/eval
"""
import argparse, json, os

import numpy as np
import torch

from .l1_any import code_tile, load_l1
from .model import pad32


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=512); ap.add_argument("--split", default="test")
    ap.add_argument("--max-files", type=int, default=0)
    g = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, comp, a, kind = load_l1(g.ckpt, dev)
    meta = json.load(open(os.path.join(g.data, "meta.json")))
    files = [(s, m) for s, m in sorted(meta.items()) if m["split"] == g.split]
    if g.max_files:
        files = files[: g.max_files]
    os.makedirs(g.out, exist_ok=True)
    res = {}
    for stem, m in files:
        P = np.load(os.path.join(g.data, m["crops"][0])).astype(np.float32)
        black, rng = m["black"], m["white"] - m["black"]
        x = torch.from_numpy(np.clip((P - black) / rng, 0, 1))[None].to(dev)
        H, W = x.shape[-2:]
        xh = torch.zeros_like(x); nbytes = 0; ntiles = 0
        for y0 in range(0, H, g.tile):
            for x0 in range(0, W, g.tile):
                t = x[..., y0:y0 + g.tile, x0:x0 + g.tile]
                tp, (h, w) = pad32(comp.fwd(t))
                nb, dec = code_tile(net, kind, tp)
                nbytes += nb; ntiles += 1; dec = dec[..., :h, :w]
                xh[..., y0:y0 + h, x0:x0 + w] = comp.inv(dec.clamp(0, 1))
        dn = np.clip(np.rint(xh[0].cpu().numpy() * rng + black), 0, m["white"]).astype(np.uint16)
        np.save(os.path.join(g.out, f"{stem}_l1.npy"), dn)
        n_sensor = 4 * H * W
        res[stem] = dict(bytes=nbytes, bpp=8 * nbytes / n_sensor, tiles=ntiles, shape=[4, H, W], density=m["density"])
        print(stem, f"L1 {res[stem]['bpp']:.3f} bpp", flush=True)
    json.dump(dict(ckpt=g.ckpt, args=a, files=res), open(os.path.join(g.out, "l1.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
