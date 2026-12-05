#!/usr/bin/env bash
# 5 Dec 2026 (author: "yes, queue the G1a baseline after stage 2"). After tools/queue_charm_stage1_stage2.sh has finished (stage 2,
# charm, path R), train the uncompressed-RAW baseline (configs/rawdet_baseline_retinanet_pascal.py): same data, index, calibration,
# schedule and seed, no codec. 12 epochs, val every epoch, through run_job. The test split is not evaluated here.
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; DATA=/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF; MMDET=../ECCV_RAW_Adapter/mmdetection_github
log() { echo "$(date '+%F %T') $*"; }
log "waiting for queue_charm_stage1_stage2"
until grep -q "queue_charm_stage1_stage2 finished" logs/queue_charm_stage1_stage2.log 2>/dev/null; do
  pgrep -f queue_charm_stage1_stage2.sh > /dev/null || { log "stage-2 queue ended without finishing; stop (see its log)"; exit 1; }
  sleep 300
done
[ -f $DATA/index.json ] && [ -f $DATA/calib.json ] || { log "no PASCAL index or calibration; stop"; exit 1; }
N=baseline_pascal_raw_s0
PYTHONPATH=$PWD $PY tools/run_job.py --name $N -- $PY $MMDET/tools/train.py configs/rawdet_baseline_retinanet_pascal.py \
    --work-dir runs/$N --cfg-options randomness.seed=0 randomness.deterministic=False
log "$N exit $?"
log "queue_g1a_baseline finished"
