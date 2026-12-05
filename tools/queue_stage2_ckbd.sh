#!/usr/bin/env bash
# 5 Dec 2026 (author: "yes, run stage 2 with checkerboard too"): stage 2, path R, from the checkerboard stage 1 (runs/jgcodec_l0.05_s0),
# configs/rawjointgad_retinanet_pascal.py; identical to stage2_pascal_R_charm_l0.05_s0 except the entropy model. Compares the two
# entropy models at equal detection accuracy (rate-accuracy). Runs after the G1a baseline (tools/queue_g1a_baseline.sh).
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; DATA=/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF; MMDET=../ECCV_RAW_Adapter/mmdetection_github
log() { echo "$(date '+%F %T') $*"; }
log "waiting for queue_g1a_baseline"
until grep -q "queue_g1a_baseline finished" logs/queue_g1a_baseline.log 2>/dev/null; do
  pgrep -f queue_g1a_baseline.sh > /dev/null || { log "baseline queue ended without finishing; stop (see its log)"; exit 1; }
  sleep 300
done
[ -f $DATA/index.json ] && [ -f $DATA/calib.json ] || { log "no PASCAL index or calibration; stop"; exit 1; }
S1=runs/jgcodec_l0.05_s0/stage1_for_mmdet.pth
[ -f $S1 ] || $PY tools/convert_stage1.py runs/jgcodec_l0.05_s0/last.pth $S1 || { log "convert failed; stop"; exit 1; }
N=stage2_pascal_R_l0.05_s0
PYTHONPATH=$PWD $PY tools/run_job.py --name $N -- $PY $MMDET/tools/train.py configs/rawjointgad_retinanet_pascal.py \
    --work-dir runs/$N --cfg-options load_from=$S1 randomness.seed=0 randomness.deterministic=False
log "$N exit $?"
log "queue_stage2_ckbd finished"
