"""Checks of rawdet/nod.py on the NOD NEFs on disk (val split only; test is never opened for design work).
    OMP_NUM_THREADS=4 nice -n 10 ~/miniconda3/envs/openmmlab/bin/python -I tools/test_nod_loader.py <index.json> <calib.json>
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from rawdet.nod import NOD_TO_OURS, load_coco  # noqa: E402
from rawdet.pascal import CLASSES, map_boxes  # noqa: E402

index, calib = sys.argv[1], sys.argv[2]
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c
res = []
idx = json.load(open(index)); cal = json.load(open(calib))
root = os.path.dirname(os.path.dirname(next(iter(idx.values()))["nef"]))

ann = load_coco(os.path.join(root, "annotations", "raw_new_Nikon750_val.json"))
res.append(ok(len(ann) == 400 and sum(len(b) for b, _ in ann.values()) == 2720, "val annotations: 400 images, 2720 boxes"))
res.append(ok([CLASSES[NOD_TO_OURS[i]] for i in (1, 2, 3)] == ["person", "bicycle", "car"], "class mapping by name"))

val = {s: e for s, e in idx.items() if e["split"] == "val"}
e0 = next(iter(val.values()))
res.append(ok(e0["offset"] == [0, 0] and e0["black"] == 600 and e0["white"] == 16383 and e0["shape"] == [4, 1320, 1984],
              f"NEF geometry: offset {e0['offset']}, black {e0['black']}, white {e0['white']}, packed {e0['shape']}"))
inside = []
for s, e in val.items():
    b = map_boxes(np.array(e["boxes_ref"], np.float32).reshape(-1, 4), cal, e["offset"])
    inside.append(((b[:, 0] >= -1) & (b[:, 1] >= -1) & (b[:, 2] <= e["shape"][2] + 1) & (b[:, 3] <= e["shape"][1] + 1)).all())
res.append(ok(all(inside), f"every mapped val box inside the packed frame ({len(val)} images)"))

from mmdet.utils import register_all_modules  # noqa: E402
register_all_modules()
import rawdet.nod  # noqa: F401,E402
from mmdet.registry import DATASETS  # noqa: E402
ds = DATASETS.build(dict(type="NODRawNEF", ann_file=index, calib_file=calib, split="val", data_root="", pipeline=[
    dict(type="LoadNEFPlanes"), dict(type="LoadAnnotations", with_bbox=True),
    dict(type="RawRandomCropFlip", crop_size=(512, 512), flip_prob=1.0),
    dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "noise", "black", "white"))]))
s = ds[0]
x = s["inputs"]
res.append(ok(len(ds) == len(val) and tuple(x.shape) == (4, 512, 512), f"pipeline: {len(ds)} images, inputs {tuple(x.shape)}, "
              f"{len(s['data_samples'].gt_instances)} boxes in the crop"))
print("ALL PASS" if all(res) else "SOME FAILED")
