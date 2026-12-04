#!/usr/bin/env bash
# 4 Dec 2026 (author request: "autoregressive (Balle) + GAD + self-attention ... evaluate each method"): entropy-model screening
# for the task layer on the frozen JointGAD front (rawcodec/screen_entropy.py; identical integer symbols, rate only, 10k steps,
# seed 0, val split). Five short jobs, one at a time through run_job; starts after row H (queue_l2f_after_g.sh) has finished.
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; L1=runs/jgcodec_l0.05_s0/last.pth
log() { echo "$(date '+%F %T') $*"; }
until grep -q "queue_l2f_after_g finished" logs/queue_l2f_after_g.log 2>/dev/null; do sleep 300; done
for V in hyper ckbd charm charm_attn ar; do
  N=screen_${V}_s0
  $PY tools/run_job.py --name $N -- $PY -m rawcodec.screen_entropy --l1 $L1 --data $PK --variant $V --out runs/$N \
      --iters 10000 --val-every 2500 --seed 0
  [ -f runs/$N/DONE ] && log "$N done" || log "$N did not finish"
done
log "queue_screen_entropy finished"
