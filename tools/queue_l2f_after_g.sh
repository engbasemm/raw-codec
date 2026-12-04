#!/usr/bin/env bash
# 4 Dec 2026 (author approved): row H, the L2 with a better per-pixel distribution (rawcodec/l2f.py: fractional mean,
# Gaussian/Laplace mixture, the known noise as an input) on the same L1 as rows D/E (l1_lin_l0.05_s0), 20k steps, seed 0, same
# data and schedule as row D, so the only change is the distribution. Starts after row G (queue_nol1_control.sh) has finished.
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; L1=l1_lin_l0.05_s0
log() { echo "$(date '+%F %T') $*"; }
until grep -q "queue_nol1_control finished" logs/queue_nol1_control.log 2>/dev/null; do sleep 300; done
N=l2spf_on_${L1}_s0
$PY tools/run_job.py --name $N -- $PY -m rawcodec.train_l2 --arch spatialf --l1 runs/$L1/last.pth --data $PK --out runs/$N \
    --iters 20000 --val-every 5000 --seed 0
if [ -f runs/$N/DONE ]; then
  $PY tools/run_job.py --name eval_$N -- $PY -m rawcodec.eval_l2_learned --l2 runs/$N/last.pth --data $PK \
      --l1-eval runs/$L1/eval_val --floor runs/$L1/eval_val/l2_summary.json --out runs/$N/eval_val
  log "$N evaluated"
else log "$N did not finish"; fi
log "queue_l2f_after_g finished"
