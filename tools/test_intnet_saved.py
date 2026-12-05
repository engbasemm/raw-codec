"""The saved device-independent codec (int_codec.pth from rawcodec/eval_int.py) decodes streams written by a freshly converted
codec exactly (stored tables = the ones used to encode): the cross-machine path. CPU only.
    python tools/test_intnet_saved.py <int_codec.pth>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from rawcodec.eval_int import build, load_codec
from rawcodec.intnet import side_inputs
from rawcodec.model import pad32

path = sys.argv[1]; s = torch.load(path, map_location="cpu")
fresh1, fresh2 = build(*s["src"]); fresh1.to_device("cpu")
saved1, saved2 = load_codec(path, "cpu")
DATA = "/media/PortableHDD/06_Datasets/rawpixls_cc0_packed"; meta = json.load(open(os.path.join(DATA, "meta.json")))
stem = [k for k, m in sorted(meta.items()) if m["split"] == "val"][1]; m = meta[stem]; b, w = float(m["black"]), float(m["white"])
P = torch.from_numpy(np.load(os.path.join(DATA, m["crops"][0])).astype(np.float64)[:, :256, :256])[None]
tp, (h, ww) = pad32(((P - b) / (w - b)).clamp(0, 1).float())
with torch.no_grad():
    e = fresh1.compress(tp)
    XH = fresh1.decompress(e["strings"], e["shape"], b, w)[..., :h, :ww]
    XH2 = saved1.decompress(e["strings"], e["shape"], b, w)[..., :h, :ww]
    ok = torch.equal(XH, XH2)
    for k in (0.0, 0.5):
        d, wd, _ = side_inputs(m, k, P, XH); xh, aux = fresh2.inputs(XH, b, w, m["noise"], wd)
        st = fresh2.compress(xh, aux, k, d)
        xh2, aux2 = saved2.inputs(XH2, b, w, m["noise"], wd)
        ok &= torch.equal(saved2.decompress(st, xh2, aux2, k), d)
print("PASS" if ok else "FAIL", "saved codec decodes the fresh codec's streams exactly")
