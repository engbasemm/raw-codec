#!/usr/bin/env bash
# 5 Dec 2026 (author approved "go ahead"): stage-2 joint training, path R, on PASCAL RAW (configs/rawjointgad_retinanet_pascal.py),
# starting from the stage-1 JointGAD codec (runs/jgcodec_l0.05_s0). Order (one GPU job at a time):
#   1. wait for row I (queue_l2f_50k finished) and for PASCAL RAW's DONE marker (tools/fetch_pascal_full.sh);
#   2. index (tools/index_pascal.py: val = 10 % of train.txt, seed 0; test = val.txt, never used here) and box calibration on the
#      train split against the 600 x 400 PNGs (tools/calib_pascal_boxes.py; exits 1 if the mapping is not one global transform;
#      then the queue stops: inspect before training);
#   3. convert the stage-1 checkpoint; 4. train 12 epochs, val every epoch, seed 0, through run_job (thermal protocol).
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; DATA=/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF
LOC=../ECCV_RAW_Adapter/data/PASCAL_RAW; MMDET=../ECCV_RAW_Adapter/mmdetection_github
log() { echo "$(date '+%F %T') $*"; }
until grep -q "queue_l2f_50k finished" logs/queue_l2f_50k.log 2>/dev/null; do sleep 300; done
log "row I done; waiting for PASCAL RAW"
until [ -f $DATA/DONE ]; do [ -f $DATA/FAILED ] && { log "PASCAL extraction FAILED; stop"; exit 1; }; sleep 300; done
log "PASCAL: $(cat $DATA/DONE)"
[ -f $DATA/index.json ] || OMP_NUM_THREADS=4 nice -n 15 $PY tools/index_pascal.py --nef-root $DATA --ann $LOC/annotations \
    --split-dir $LOC/trainval --out $DATA/index.json --workers 4 || { log "index failed; stop"; exit 1; }
if [ ! -f $DATA/calib.json ]; then
  OMP_NUM_THREADS=4 nice -n 15 $PY tools/calib_pascal_boxes.py --index $DATA/index.json --jpg $LOC/png --ext .png \
      --out $DATA/calib_candidate.json --n 30 || { log "calibration spread too large or failed: inspect $DATA/calib_candidate.json; stop"; exit 1; }
  cp $DATA/calib_candidate.json $DATA/calib.json; cp $DATA/calib.json evidence/calib_pascal_train30.json
fi
S1=runs/jgcodec_l0.05_s0/stage1_for_mmdet.pth
[ -f $S1 ] || $PY tools/convert_stage1.py runs/jgcodec_l0.05_s0/last.pth $S1 || { log "convert failed; stop"; exit 1; }
N=stage2_pascal_R_l0.05_s0
PYTHONPATH=$PWD $PY tools/run_job.py --name $N -- $PY $MMDET/tools/train.py configs/rawjointgad_retinanet_pascal.py \
    --work-dir runs/$N --cfg-options load_from=$S1 randomness.seed=0 randomness.deterministic=False
log "$N exit $?"
log "queue_stage2_pascal finished"
