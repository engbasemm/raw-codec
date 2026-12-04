"""CPU check of stage 2 (configs/rawjointgad_retinanet_pascal.py) before the PASCAL NEFs are on disk: synthetic index with the
raw.pixls.us Nikon D3200 NEF and one real PASCAL annotation; the config builds; a stage-1 checkpoint (runs/smoke_jgcodec)
converts and loads into the detector with every codec/stem key matched; one training step and one inference run.
    OMP_NUM_THREADS=4 nice -n 10 ~/miniconda3/envs/openmmlab/bin/python tools/test_joint_config.py
"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np
import torch
from mmengine.config import Config
from mmengine.runner.checkpoint import load_checkpoint
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules
register_all_modules()
import rawdet.models, rawdet.pascal  # noqa: F401,E402
from rawdet.pascal import parse_voc, read_planes  # noqa: E402

NEF = "/media/PortableHDD/06_Datasets/rawpixls_cc0_sample/Nikon_-_D3200_-_12bit_12bit_compressed_Lossy_type_2_3_2_.NEF"
XML = "/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF_part_aa/PASCALRAW/annotations/2014_000001.xml"
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c
res = []
with tempfile.TemporaryDirectory() as d:
    P, off, black, white = read_planes(NEF); boxes, labels, diff, wh = parse_voc(XML)
    e = dict(nef=NEF, offset=list(off), black=black, white=white, shape=list(P.shape), noise=[dict(a=0.5, b=4.0)] * 4,
             ann_size=list(wh), boxes600=boxes.tolist(), labels=labels.tolist(), difficult=diff.astype(int).tolist())
    json.dump({"a": dict(e, split="train"), "b": dict(e, split="val")}, open(os.path.join(d, "i.json"), "w"))
    json.dump(dict(sx=6016 / 600, sy=10.0, ox=9.0, oy=6.0), open(os.path.join(d, "c.json"), "w"))
    cfg = Config.fromfile("configs/rawjointgad_retinanet_pascal.py")
    for dl in (cfg.train_dataloader, cfg.val_dataloader):
        dl.dataset.ann_file = os.path.join(d, "i.json"); dl.dataset.calib_file = os.path.join(d, "c.json")
    cfg.model.backbone.init_cfg = None; cfg.model.backbone.stem_from = None
    model = MODELS.build(cfg.model); model.init_weights()
    res.append(ok(True, "config builds the detector"))
    # stage-1 checkpoint -> detector
    subprocess.run([sys.executable, "tools/convert_stage1.py", "runs/smoke_jgcodec/last.pth", os.path.join(d, "s1.pth")], check=True,
                   capture_output=True)
    sd = torch.load(os.path.join(d, "s1.pth"), map_location="cpu")["state_dict"]
    mk = model.state_dict()
    missing = [k for k in sd if k not in mk]; shape = [k for k in sd if k in mk and mk[k].shape != sd[k].shape]
    res.append(ok(not missing and not shape, f"stage-1 keys: {len(sd)} converted, {len(missing)} unknown, {len(shape)} shape mismatches "
                  f"{(missing + shape)[:3]}"))
    load_checkpoint(model, os.path.join(d, "s1.pth"), map_location="cpu", strict=False, logger="silent")
    res.append(ok(torch.equal(model.backbone.conv1.weight, sd["backbone.conv1.weight"]), "stage-1 stem weights loaded"))
    # one training step on the real pipeline
    ds = DATASETS.build(cfg.train_dataloader.dataset)
    batch = model.data_preprocessor({"inputs": [ds[0]["inputs"], ds[0]["inputs"]],
                                     "data_samples": [ds[0]["data_samples"], ds[0]["data_samples"]]}, training=True)
    model.train(); losses = model.loss(batch["inputs"], batch["data_samples"]); tot, logs = model.parse_losses(losses)
    tot.backward()
    res.append(ok(torch.isfinite(tot).item(), "train step on the NEF pipeline: " + ", ".join(f"{k} {float(v):.3f}" for k, v in logs.items())))
    # inference on a val sample (crop of the frame, CPU)
    vs = DATASETS.build(cfg.val_dataloader.dataset)[0]
    vs["inputs"] = vs["inputs"][:, :512, :768]; vs["data_samples"].set_metainfo(dict(img_shape=(512, 768), ori_shape=(512, 768)))
    model.eval()
    with torch.no_grad():
        b = model.data_preprocessor({"inputs": [vs["inputs"]], "data_samples": [vs["data_samples"]]}, training=False)
        out = model.predict(b["inputs"], b["data_samples"])
    res.append(ok(len(out) == 1 and hasattr(out[0], "pred_instances"), f"inference: {len(out[0].pred_instances)} boxes predicted"))
print("ALL PASS" if all(res) else "SOME FAILED")
