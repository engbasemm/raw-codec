# Stage 2 with the channel-group ('charm') entropy model in the L1 codec (screening rule 1, author decision 5 Dec 2026).
# Everything else as rawjointgad_retinanet_pascal.py; load_from = the charm stage-1 checkpoint
# (runs/jgcodec_charm_l0.05_s0/stage1_for_mmdet.pth, tools/convert_stage1.py).
_base_ = ['./rawjointgad_retinanet_pascal.py']
model = dict(backbone=dict(codec=dict(context='charm')))
