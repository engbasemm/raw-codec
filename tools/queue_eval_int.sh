#!/usr/bin/env bash
# 5 Dec 2026 (author: "start the integer networks work"): after row J, the device-independent codec (integer L1 + row I's integer
# L2) on the 46 val crops with real bitstreams -> runs/int_l2spf_on_l1_lin_l0.05_s0_50k_s0/eval_val (row I_int).
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed
log() { echo "$(date '+%F %T') $*"; }
until grep -q "queue_l2f_on_stem finished" logs/queue_l2f_on_stem.log 2>/dev/null || ! pgrep -f queue_l2f_on_stem.sh >/dev/null; do sleep 120; done
N=int_l2spf_on_l1_lin_l0.05_s0_50k_s0
$PY tools/run_job.py --name eval_$N -- $PY -m rawcodec.eval_int --l1 runs/l1_lin_l0.05_s0/last.pth \
    --l2 runs/l2spf_on_l1_lin_l0.05_s0_50k_s0/last.pth --data $PK --floor runs/l1_lin_l0.05_s0/eval_val/l2_summary.json \
    --out runs/$N/eval_val
log "eval_$N exit $?"
log "queue_eval_int finished"
