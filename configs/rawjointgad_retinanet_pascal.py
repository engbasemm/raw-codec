# RAW-JointGAD v0 on PASCAL RAW original NEFs (PLAN 2a), stage 2 (joint): RetinaNet-R50 with the RAW-JointGAD backbone
# (MuZone4 -> stem F0 = L1 latent -> codec -> decoded F0_hat -> stages 1-4: path R, the detector at the receiver; author
# decision 4 Dec 2026) and the codec loss, balanced by learned uncertainties. path='S' (stages on F0 before coding) for comparison.
# Data: rawdet.pascal (NEF read on the fly, 4 Bayer planes, never resized; boxes through the measured calibration).
# Splits: 'train' (90 % of the official train.txt), 'val' (10 %, design choices), 'test' (official val.txt, reported only).
# Evaluation as paper 1: VOC mAP at IoU 0.5, 11 points, last epoch. Run from paper2_raw_codec with PYTHONPATH=. :
#   python <mmdet>/tools/train.py configs/rawjointgad_retinanet_pascal.py --work-dir runs/<name> --cfg-options randomness.seed=0
_base_ = ['../../ECCV_RAW_Adapter/mmdetection_github/configs/_base_/models/retinanet_r50_fpn.py',
          '../../ECCV_RAW_Adapter/mmdetection_github/configs/_base_/default_runtime.py']
custom_imports = dict(imports=['rawdet.models', 'rawdet.pascal'], allow_failed_imports=False)

DATA = '/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF/'
INDEX, CALIB = DATA + 'index.json', DATA + 'calib.json'     # tools/index_pascal.py, tools/calib_pascal_boxes.py
STAGE1 = None   # converted stage-1 checkpoint (tools/convert_stage1.py), set with --cfg-options load_from=...

model = dict(
    type='RawJointGADRetinaNet', lmbda=0.05, uncertainty=True, aux_weight=1.0,
    data_preprocessor=dict(type='DetDataPreprocessor', mean=[0.0], std=[1.0], bgr_to_rgb=False, pad_size_divisor=32),
    backbone=dict(type='RawJointGADResNet', depth=50, frozen_stages=-1, norm_eval=True, path='R',   # the stem is the latent: trains
                  stem_from='torchvision://resnet50',
                  init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
    bbox_head=dict(num_classes=3))

meta_keys = ('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'noise', 'black', 'white')
train_pipeline = [dict(type='LoadNEFPlanes'), dict(type='LoadAnnotations', with_bbox=True),
                  dict(type='RawRandomCropFlip', crop_size=(512, 512), flip_prob=0.5),
                  dict(type='PackDetInputs', meta_keys=meta_keys)]
test_pipeline = [dict(type='LoadNEFPlanes'), dict(type='LoadAnnotations', with_bbox=True),       # full frame, never resized
                 dict(type='PackDetInputs', meta_keys=meta_keys)]

ds = dict(type='PascalRawNEF', data_root='', ann_file=INDEX, calib_file=CALIB)
train_dataloader = dict(batch_size=4, num_workers=4, persistent_workers=True, sampler=dict(type='DefaultSampler', shuffle=True),
                        batch_sampler=dict(type='AspectRatioBatchSampler'),
                        dataset=dict(**ds, split='train', pipeline=train_pipeline, filter_cfg=dict(filter_empty_gt=False)))
val_dataloader = dict(batch_size=1, num_workers=2, persistent_workers=True, drop_last=False,
                      sampler=dict(type='DefaultSampler', shuffle=False),
                      dataset=dict(**ds, split='val', pipeline=test_pipeline, test_mode=True))
test_dataloader = dict(batch_size=1, num_workers=2, persistent_workers=True, drop_last=False,
                       sampler=dict(type='DefaultSampler', shuffle=False),
                       dataset=dict(**ds, split='test', pipeline=test_pipeline, test_mode=True))
val_evaluator = dict(type='VOCMetric', metric='mAP', eval_mode='11points')
test_evaluator = val_evaluator

# Schedule: paper 1's 12-epoch protocol (decay after epochs 8 and 11), last epoch reported. AdamW because the entropy models
# train with Adam in CompressAI; this is a design choice to be checked on the val split, never on test.
optim_wrapper = dict(type='OptimWrapper', optimizer=dict(type='AdamW', lr=1e-4, weight_decay=1e-4),
                     clip_grad=dict(max_norm=35, norm_type=2))
max_epochs = 12
param_scheduler = [dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
                   dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True, milestones=[8, 11], gamma=0.1)]
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
val_cfg = dict(type='ValLoop'); test_cfg = dict(type='TestLoop')
default_hooks = dict(checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=1))
load_from = STAGE1
