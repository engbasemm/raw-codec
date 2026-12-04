"""PASCAL RAW with the original NEFs (Nikon D3200, 6034 x 4012 visible, RGGB, 12 bit) for RAW-JointGAD (PLAN 2a). MMDetection
dataset + transforms; the NEF is read on the fly (rawpy, no demosaicing), because unpacked 16-bit planes of all 4,259 images
would need ~200 GB against ~90 GB of NEFs.

Coordinates
- Annotations are VOC XML in the 10x-downscaled 600 x 400 frame (PASCALRAW/annotations). The mapping to the sensor's visible
  grid, u = sx x + ox, v = sy y + oy, is MEASURED by tools/calib_pascal_boxes.py on the NEFs (registration of the downscaled RAW
  against the 600 x 400 images) and read from its JSON; it is never assumed. Candidate from the image geometry: the camera JPEG is
  6016 x 4000 inside 6034 x 4012 (ox ~ 9, oy ~ 6, sx = 6016 / 600, sy = 4000 / 400).
- The mosaic is shifted to canonical RGGB by dropping (dy, dx) leading rows / columns (same rule as tools/floor_check.load);
  packed-plane coordinates are then ((u - dx) / 2, (v - dy) / 2).
- The pipeline never resizes: the noise model and the Bayer grid hold only at native resolution. Training crops; flips are done in
  the mosaic (mirror, drop one pixel, repack), so every plane keeps its colour.

Index (tools/index_pascal.py): one JSON entry per image with nef, split, offset, black, white, packed shape, per-plane noise fit,
boxes in the 600 x 400 frame, labels, difficult flags.
"""
import json
import os
import xml.etree.ElementTree as ET

import numpy as np

CLASSES = ("car", "person", "bicycle")         # PASCAL RAW's three classes, in paper 1's order (RAW-Adapter configs)


def read_planes(path):
    """NEF -> (4, H, W) uint16 canonical RGGB planes, (dy, dx) offset, black, white."""
    import rawpy
    with rawpy.imread(path) as r:
        if r.raw_pattern is None or r.raw_pattern.shape != (2, 2):
            raise ValueError("not a 2x2 Bayer mosaic")
        m = r.raw_image_visible.copy()
        desc = r.color_desc.decode(); pat = r.raw_pattern
        black = float(np.mean(r.black_level_per_channel)); white = int(r.white_level)
    white = max(white, int(m.max()))
    names = [desc[pat[i, j]] for i in (0, 1) for j in (0, 1)]
    for dy in (0, 1):
        for dx in (0, 1):
            blk = [names[((i + dy) % 2) * 2 + (j + dx) % 2] for i in (0, 1) for j in (0, 1)]
            if blk[0] == "R" and blk[3] == "B":
                m = m[dy:, dx:]; m = m[: m.shape[0] // 2 * 2, : m.shape[1] // 2 * 2]
                return np.stack([m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2]]), (dy, dx), black, white
    raise ValueError(f"unexpected CFA {names}")


def parse_voc(xml_path):
    root = ET.parse(xml_path).getroot()
    boxes, labels, diff = [], [], []
    for o in root.findall("object"):
        name = o.find("name").text.strip()
        if name not in CLASSES:
            continue
        b = o.find("bndbox")
        boxes.append([float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
        labels.append(CLASSES.index(name))
        d = o.find("difficult"); diff.append(int(d.text) if d is not None else 0)
    size = root.find("size")
    wh = (int(size.find("width").text), int(size.find("height").text)) if size is not None else (600, 400)
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(labels, np.int64), np.array(diff, bool), wh


def map_boxes(boxes600, calib, offset):
    """600 x 400 frame -> packed-plane coordinates. calib: dict(sx, sy, ox, oy) (sensor visible grid); offset: (dy, dx)."""
    b = np.asarray(boxes600, np.float32).copy()
    u = lambda x: (calib["sx"] * x + calib["ox"] - offset[1]) / 2.0
    v = lambda y: (calib["sy"] * y + calib["oy"] - offset[0]) / 2.0
    b[:, 0], b[:, 2] = u(b[:, 0]), u(b[:, 2]); b[:, 1], b[:, 3] = v(b[:, 1]), v(b[:, 3])
    return b


def flip_packed(P, boxes, direction):
    """Bayer-correct flip of (4, H, W) planes: mirror the mosaic, drop its first row / column, repack (one plane row / column is
    lost). Box coordinates (packed) follow: mosaic u -> 2W - 1 - u, i.e. packed x -> W - 0.5 - x."""
    from rawcodec.data import pack, unpack
    H, W = P.shape[1:]
    M = unpack(P)
    b = boxes.copy()
    if direction == "horizontal":
        P2 = pack(M[:, ::-1][:, 1:])
        b[:, 0], b[:, 2] = W - 0.5 - boxes[:, 2], W - 0.5 - boxes[:, 0]
    else:
        P2 = pack(M[::-1, :][1:, :])
        b[:, 1], b[:, 3] = H - 0.5 - boxes[:, 3], H - 0.5 - boxes[:, 1]
    h2, w2 = P2.shape[1:]
    b[:, 0::2] = b[:, 0::2].clip(0, w2); b[:, 1::2] = b[:, 1::2].clip(0, h2)
    return P2, b


def crop_packed(P, boxes, labels, y, x, h, w, min_side=2.0):
    """Crop planes and keep the boxes that still have both sides >= min_side packed pixels (clipped to the crop)."""
    Pc = P[:, y:y + h, x:x + w]
    b = boxes.copy(); b[:, 0::2] -= x; b[:, 1::2] -= y
    b[:, 0::2] = b[:, 0::2].clip(0, w); b[:, 1::2] = b[:, 1::2].clip(0, h)
    keep = ((b[:, 2] - b[:, 0]) >= min_side) & ((b[:, 3] - b[:, 1]) >= min_side)
    return Pc, b[keep], labels[keep], keep


# ------------------------------------------------------------------ MMDetection integration
try:
    from mmcv.transforms import BaseTransform
    from mmdet.datasets.base_det_dataset import BaseDetDataset
    from mmdet.registry import DATASETS, TRANSFORMS
    _MM = True
except ImportError:                                               # numpy-only use (index / calibration tools)
    _MM = False

if _MM:
    @DATASETS.register_module()
    class PascalRawNEF(BaseDetDataset):
        """ann_file: the index JSON of tools/index_pascal.py; split: 'train', 'val' (held out from train.txt) or 'test' (val.txt);
        calib_file: the JSON of tools/calib_pascal_boxes.py."""
        METAINFO = dict(classes=CLASSES, palette=[(220, 20, 60), (0, 0, 142), (119, 11, 32)])

        def __init__(self, split="train", calib_file=None, nef_root=None, **kwargs):
            self.split, self.calib_file, self.nef_root = split, calib_file, nef_root
            super().__init__(**kwargs)

        def load_data_list(self):
            idx = json.load(open(self.ann_file))
            calib = json.load(open(self.calib_file))
            out = []
            for stem, e in sorted(idx.items()):
                if e["split"] != self.split:
                    continue
                im = calib.get("images", {}).get(stem)                 # per-image mapping (NOD) when measured and passed its checks
                c = im if im is not None and im.get("use") else calib
                b = map_boxes(np.array(e.get("boxes_ref", e.get("boxes600")), np.float32).reshape(-1, 4), c, e["offset"])
                inst = [dict(bbox=bb.tolist(), bbox_label=int(l), ignore_flag=int(d))
                        for bb, l, d in zip(b, e["labels"], e["difficult"])]
                nef = e["nef"] if os.path.isabs(e["nef"]) or not self.nef_root else os.path.join(self.nef_root, e["nef"])
                out.append(dict(img_path=nef, img_id=stem, height=e["shape"][1], width=e["shape"][2], instances=inst,
                                noise=e["noise"], black=e["black"], white=e["white"], offset=e["offset"]))
            return out

    @TRANSFORMS.register_module()
    class LoadNEFPlanes(BaseTransform):
        """img: (H, W, 4) float32, (DN - black) / (white - black), not clipped above 1 (codes above white are kept)."""

        def transform(self, results):
            P, off, black, white = read_planes(results["img_path"])
            assert list(off) == list(results["offset"]), "offset differs from the index"
            img = (P.astype(np.float32) - black) / (white - black)
            results["img"] = np.ascontiguousarray(img.transpose(1, 2, 0))
            results["img_shape"] = results["ori_shape"] = img.shape[1:]
            results["scale_factor"] = (1.0, 1.0)      # never resized (noise model and Bayer grid)
            return results

    @TRANSFORMS.register_module()
    class RawRandomCropFlip(BaseTransform):
        """Random crop of crop_size (packed pixels, even) and Bayer-correct horizontal flip with probability flip_prob.
        Works on results['img'] (H, W, 4) and gt_bboxes / gt_bboxes_labels / gt_ignore_flags (after LoadAnnotations)."""

        def __init__(self, crop_size=(512, 512), flip_prob=0.5, min_side=2.0, tries=10):
            self.crop_size, self.flip_prob, self.min_side, self.tries = crop_size, flip_prob, min_side, tries

        def transform(self, results):
            P = results["img"].transpose(2, 0, 1)
            boxes = results["gt_bboxes"].numpy() if hasattr(results["gt_bboxes"], "numpy") else np.asarray(results["gt_bboxes"])
            boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
            labels = np.asarray(results["gt_bboxes_labels"]); ign = np.asarray(results["gt_ignore_flags"])
            if np.random.rand() < self.flip_prob:
                P, boxes = flip_packed(P, boxes, "horizontal")
            H, W = P.shape[1:]; h, w = min(self.crop_size[0], H), min(self.crop_size[1], W)
            for _ in range(self.tries):                           # prefer crops that keep at least one object
                y, x = np.random.randint(0, H - h + 1), np.random.randint(0, W - w + 1)
                Pc, b, l, keep = crop_packed(P, boxes, labels, y, x, h, w, self.min_side)
                if len(b) or not len(boxes):
                    break
            from mmdet.structures.bbox import HorizontalBoxes
            results["img"] = np.ascontiguousarray(Pc.transpose(1, 2, 0))
            results["img_shape"] = (h, w)
            results["gt_bboxes"] = HorizontalBoxes(b.reshape(-1, 4))
            results["gt_bboxes_labels"] = l; results["gt_ignore_flags"] = ign[keep]
            return results
