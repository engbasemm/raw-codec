#!/usr/bin/env bash
# 5 Dec 2026 (author: "run row H on stem L1"; supervisor review v1.2, N4 "Which L1"): row H's coder (spatialf, fractional mean,
# 20k steps, seed 0) on the RAW-JointGAD stem codec L1 (runs/jgcodec_l0.05_s0) = row F with row H's coder; then real bitstreams on
# the val crops, against the floor of that L1's evaluation. Row label: J.
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; L1=jgcodec_l0.05_s0
log() { echo "$(date '+%F %T') $*"; }
N=l2spf_on_${L1}_s0
$PY tools/run_job.py --name $N -- $PY -m rawcodec.train_l2 --arch spatialf --l1 runs/$L1/last.pth --data $PK --out runs/$N \
    --iters 20000 --val-every 5000 --seed 0
if [ -f runs/$N/DONE ]; then
  $PY tools/run_job.py --name eval_$N -- $PY -m rawcodec.eval_l2_learned --l2 runs/$N/last.pth --data $PK \
      --l1-eval runs/$L1/eval_val --floor runs/$L1/eval_val/l2_summary.json --out runs/$N/eval_val
  log "$N evaluated"
else log "$N did not finish"; fi
log "queue_l2f_on_stem finished"
