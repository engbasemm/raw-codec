"""Checks of rawdet/pascal.py on the raw.pixls.us Nikon D3200 NEF (the PASCAL RAW camera), before the PASCAL NEFs are on disk.
    OMP_NUM_THREADS=4 nice -n 10 ~/miniconda3/envs/openmmlab/bin/python tools/test_pascal_loader.py
"""
import json, os, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from rawdet.pascal import crop_packed, flip_packed, map_boxes, parse_voc, read_planes  # noqa: E402

NEF = "/media/PortableHDD/06_Datasets/rawpixls_cc0_sample/Nikon_-_D3200_-_12bit_12bit_compressed_Lossy_type_2_3_2_.NEF"
XML = "/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF_part_aa/PASCALRAW/annotations/2014_000001.xml"
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c
res = []

P, off, black, white = read_planes(NEF)
res.append(ok(P.shape[0] == 4 and P.dtype == np.uint16 and tuple(off) == (0, 0), f"read_planes: {P.shape}, offset {off}, black {black}, white {white}"))

# flip / crop keep boxes on the same content: paint a box with a tag value in every plane, transform, check the tag stays inside
T = P.copy(); box = np.array([[100.3, 50.7, 180.2, 140.9]], np.float32)
T[:, 51:140, 101:180] = 4095
for d in ("horizontal", "vertical"):
    T2, b2 = flip_packed(T, box, d)
    x1, y1, x2, y2 = b2[0]; inner = T2[:, int(np.ceil(y1)) + 1:int(y2) - 1, int(np.ceil(x1)) + 1:int(x2) - 1]
    res.append(ok(inner.size > 0 and (inner == 4095).all(), f"flip {d}: tagged region stays inside the mapped box {np.round(b2[0], 1)}"))
    # colour order: the flipped mosaic must still be RGGB -> plane means stay in the same order as before
    C = np.stack([np.full((64, 96), v, np.uint16) for v in (100, 200, 210, 300)])     # R, G1, G2, B tagged by value
    C2, _ = flip_packed(C, box[:0], d)
    res.append(ok(all((C2[i] == v).all() for i, v in enumerate((100, 200, 210, 300))), f"flip {d}: every plane keeps its colour (exact)"))
Pc, bc, lc, keep = crop_packed(T, box, np.array([1]), 40, 90, 200, 200)
x1, y1, x2, y2 = bc[0]; inner = Pc[:, int(np.ceil(y1)) + 1:int(y2) - 1, int(np.ceil(x1)) + 1:int(x2) - 1]
res.append(ok(len(bc) == 1 and (inner == 4095).all(), "crop: box follows the crop"))
_, bc2, _, _ = crop_packed(T, box, np.array([1]), 1000, 1000, 200, 200)
res.append(ok(len(bc2) == 0, "crop: a box outside the crop is dropped"))

boxes, labels, diff, wh = parse_voc(XML)
mb = map_boxes(boxes, dict(sx=6016 / 600, sy=10.0, ox=9.0, oy=6.0), (0, 0))
res.append(ok(wh == (600, 400) and (mb[:, 2] <= P.shape[2] + 1).all(), f"parse_voc + map_boxes: {len(boxes)} boxes, 600x400 -> packed {np.round(mb[0], 1)}"))

# mmdet pipeline on one synthetic index entry
from mmdet.utils import register_all_modules  # noqa: E402
register_all_modules()
import rawdet.pascal  # noqa: F401,E402
from mmdet.registry import DATASETS  # noqa: E402
with tempfile.TemporaryDirectory() as d:
    idx = {"2014_000001": dict(nef=NEF, split="train", offset=[0, 0], black=black, white=white, shape=list(P.shape),
                               noise=[dict(a=0.5, b=4.0)] * 4, ann_size=[600, 400], boxes600=boxes.tolist(),
                               labels=labels.tolist(), difficult=diff.astype(int).tolist())}
    json.dump(idx, open(os.path.join(d, "i.json"), "w"))
    json.dump(dict(sx=6016 / 600, sy=10.0, ox=9.0, oy=6.0), open(os.path.join(d, "c.json"), "w"))
    ds = DATASETS.build(dict(type="PascalRawNEF", ann_file=os.path.join(d, "i.json"), calib_file=os.path.join(d, "c.json"),
                             split="train", data_root="", pipeline=[
                                 dict(type="LoadNEFPlanes"), dict(type="LoadAnnotations", with_bbox=True),
                                 dict(type="RawRandomCropFlip", crop_size=(512, 512), flip_prob=1.0),
                                 dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "noise",
                                                                       "black", "white"))]))
    s = ds[0]
    x, meta = s["inputs"], s["data_samples"].metainfo
    res.append(ok(tuple(x.shape) == (4, 512, 512) and "noise" in meta and len(s["data_samples"].gt_instances) >= 0,
                  f"pipeline: inputs {tuple(x.shape)} {x.dtype}, {len(s['data_samples'].gt_instances)} boxes, meta keys ok"))
print("ALL PASS" if all(res) else "SOME FAILED")
