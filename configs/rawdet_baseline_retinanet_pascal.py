# Gate G1a baseline: the same detector on UNCOMPRESSED RAW (author approved 5 Dec 2026). Identical to rawjointgad_retinanet_pascal.py
# (data, crops, schedule, optimizer, seed, MuZone4 + 4-plane ResNet-50 stem, ImageNet initialisation) except: no codec (the stages
# read F0, path 'S'), so the loss is the detection loss alone (no uncertainty weighting: one term), and no stage-1 checkpoint
# (load_from = None: a stage-1 codec checkpoint was trained for rate-distortion, not for this detector).
_base_ = ['./rawjointgad_retinanet_pascal.py']
model = dict(uncertainty=False, backbone=dict(use_codec=False, path='S'))
load_from = None
