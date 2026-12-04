#!/usr/bin/env bash
# 4 Dec 2026 (author approved, after the supervisor review): the decisive ablation. Same spatial L2 as row D (20k steps, seed 0),
# but with NO L1 input (--no-l1). Rerun of l2sp_nol1_s0, which diverged at step 8200 before the clamp-before-exp fix in l2.Head.
# Starts after queue_after_jgcodec.sh has finished (one training job at a time; run_job holds the machine lock).
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; L1=l1_lin_l0.05_s0
log() { echo "$(date '+%F %T') $*"; }
until grep -q "queue_after_jgcodec finished\|nothing done" logs/queue_after_jgcodec.log 2>/dev/null; do sleep 300; done
N=l2sp_nol1_r2_s0
$PY tools/run_job.py --name $N -- $PY -m rawcodec.train_l2 --arch spatial --no-l1 --data $PK --out runs/$N \
    --iters 20000 --val-every 5000 --seed 0
if [ -f runs/$N/DONE ]; then
  $PY tools/run_job.py --name eval_$N -- $PY -m rawcodec.eval_l2_learned --l2 runs/$N/last.pth --data $PK \
      --l1-eval runs/$L1/eval_val --floor runs/$L1/eval_val/l2_summary.json --out runs/$N/eval_val
  log "$N evaluated"
else log "$N did not finish"; fi
log "queue_nol1_control finished"
