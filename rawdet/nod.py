"""NOD (Night Object Detection, Morawski et al. 2021/2022), Nikon D750 subset, for RAW-JointGAD (mandatory second labelled
dataset, G3). Same index schema, transforms and coordinate rules as rawdet/pascal.py; only the annotation source differs.

- NEF: 3968 x 2640 visible, RGGB (pattern [[0,1],[3,2]] of 'RGBG'), black 600, white 16383 (14 bit). read_planes() of
  rawdet.pascal reads it unchanged.
- Annotations: COCO JSON (github.com/igor-morawski/RAW-NOD, raw_new_Nikon750_{train,val,test}.json), boxes [x, y, w, h] in the
  3936 x 2624 frame of the camera JPEG (the same size as the JPEG embedded in every NEF). The mapping from that frame to the
  sensor grid, u = sx x + ox, v = sy y + oy, is MEASURED by tools/calib_nod_boxes.py (registration of the RAW against the embedded
  JPEG); it is never assumed.
- Classes: person (1), bicycle (2), car (3); mapped to rawdet.pascal.CLASSES order (car, person, bicycle) so that both datasets
  share one label space.
- Splits: NOD's own. 'val' for design choices, 'test' only for reported results; 'train' is the seed-0 subset of SUBSET.json.
"""
import json

import numpy as np

from rawdet.pascal import CLASSES

NOD_TO_OURS = {1: CLASSES.index("person"), 2: CLASSES.index("bicycle"), 3: CLASSES.index("car")}
REF_SIZE = (3936, 2624)


def load_coco(path):
    """-> {stem: (boxes xyxy float32 (n, 4) in the 3936 x 2624 frame, labels int64 (n,))}, for every image in the JSON
    (images without objects get empty arrays)."""
    d = json.load(open(path))
    out = {im["id"]: ([], []) for im in d["images"]}
    for im in d["images"]:
        assert (im["width"], im["height"]) == REF_SIZE, im
    for a in d["annotations"]:
        if a["category_id"] not in NOD_TO_OURS or a.get("iscrowd", 0):
            continue
        x, y, w, h = a["bbox"]
        out[a["image_id"]][0].append([x, y, x + w, y + h]); out[a["image_id"]][1].append(NOD_TO_OURS[a["category_id"]])
    return {k: (np.array(b, np.float32).reshape(-1, 4), np.array(l, np.int64)) for k, (b, l) in out.items()}


try:
    from mmdet.registry import DATASETS
    from rawdet.pascal import PascalRawNEF

    @DATASETS.register_module()
    class NODRawNEF(PascalRawNEF):
        """ann_file: index JSON of tools/index_nod.py (boxes in 'boxes_ref'); calib_file: JSON of tools/calib_nod_perimage.py (per-image, median fallback)."""
except ImportError:
    pass
