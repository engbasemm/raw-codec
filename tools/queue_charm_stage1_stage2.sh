#!/usr/bin/env bash
# 5 Dec 2026 (author: "yes, retrain stage 1 with charm now"). Replaces tools/queue_stage2_pascal.sh. One GPU job at a time:
#   1. stage 1 with the channel-group entropy model ('charm', screening rule 1): same data, lambda, steps, schedule and seed as
#      runs/jgcodec_l0.05_s0; only --context differs;
#   2. its L1 on the val crops with real bitstreams (eval_l1), as for the checkerboard stage 1 (runs/jgcodec_l0.05_s0/eval_val);
#   3. wait for PASCAL RAW's DONE marker; index + box calibration (as queue_stage2_pascal.sh: stops if the mapping spread is large);
#   4. convert the charm stage-1 checkpoint; stage 2, path R, configs/rawjointgad_retinanet_pascal_charm.py, 12 epochs, seed 0.
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed
DATA=/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF; LOC=../ECCV_RAW_Adapter/data/PASCAL_RAW; MMDET=../ECCV_RAW_Adapter/mmdetection_github
log() { echo "$(date '+%F %T') $*"; }
L1=jgcodec_charm_l0.05_s0
if [ ! -f runs/$L1/DONE ]; then
  $PY tools/run_job.py --name $L1 -- $PY -m rawcodec.train_jointgad_codec --data $PK --out runs/$L1 --lmbda 0.05 --iters 50000 \
      --val-every 5000 --seed 0 --context charm
fi
[ -f runs/$L1/DONE ] || { log "$L1 did not finish; stop"; exit 1; }
log "$L1 finished"
[ -f runs/$L1/eval_val/l1.json ] || $PY tools/run_job.py --name eval_$L1 -- $PY -m rawcodec.eval_l1 --ckpt runs/$L1/last.pth \
    --data $PK --out runs/$L1/eval_val --split val
log "$L1 L1 evaluated"
until [ -f $DATA/DONE ]; do [ -f $DATA/FAILED ] && { log "PASCAL extraction FAILED; stop"; exit 1; }; sleep 300; done
log "PASCAL: $(cat $DATA/DONE)"
[ -f $DATA/index.json ] || OMP_NUM_THREADS=4 nice -n 15 $PY tools/index_pascal.py --nef-root $DATA --ann $LOC/annotations \
    --split-dir $LOC/trainval --out $DATA/index.json --workers 4 || { log "index failed; stop"; exit 1; }
if [ ! -f $DATA/calib.json ]; then
  OMP_NUM_THREADS=4 nice -n 15 $PY tools/calib_pascal_boxes.py --index $DATA/index.json --jpg $LOC/png --ext .png \
      --out $DATA/calib_candidate.json --n 30 || { log "calibration spread too large or failed: inspect $DATA/calib_candidate.json; stop"; exit 1; }
  cp $DATA/calib_candidate.json $DATA/calib.json; cp $DATA/calib.json evidence/calib_pascal_train30.json
fi
S1=runs/$L1/stage1_for_mmdet.pth
[ -f $S1 ] || $PY tools/convert_stage1.py runs/$L1/last.pth $S1 || { log "convert failed; stop"; exit 1; }
N=stage2_pascal_R_charm_l0.05_s0
PYTHONPATH=$PWD $PY tools/run_job.py --name $N -- $PY $MMDET/tools/train.py configs/rawjointgad_retinanet_pascal_charm.py \
    --work-dir runs/$N --cfg-options load_from=$S1 randomness.seed=0 randomness.deterministic=False
log "$N exit $?"
log "queue_charm_stage1_stage2 finished"
