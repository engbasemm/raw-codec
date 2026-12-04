#!/usr/bin/env bash
# 5 Dec 2026 (author approved): row H at 50k steps (row I), same settings as row E (50k, val every 10k, seed 0) with the
# row H residual coder (spatialf), so I vs E isolates the distribution at the longer budget. Starts after the screening.
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; L1=l1_lin_l0.05_s0
log() { echo "$(date '+%F %T') $*"; }
until grep -q "queue_screen_entropy finished" logs/queue_screen_entropy.log 2>/dev/null; do sleep 300; done
N=l2spf_on_${L1}_50k_s0
$PY tools/run_job.py --name $N -- $PY -m rawcodec.train_l2 --arch spatialf --l1 runs/$L1/last.pth --data $PK --out runs/$N \
    --iters 50000 --val-every 10000 --seed 0
if [ -f runs/$N/DONE ]; then
  $PY tools/run_job.py --name eval_$N -- $PY -m rawcodec.eval_l2_learned --l2 runs/$N/last.pth --data $PK \
      --l1-eval runs/$L1/eval_val --floor runs/$L1/eval_val/l2_summary.json --out runs/$N/eval_val
  log "$N evaluated"
else log "$N did not finish"; fi
log "queue_l2f_50k finished"
