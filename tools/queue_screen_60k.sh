#!/usr/bin/env bash
# 5 Dec 2026: convergence check of the entropy-model screening. At 10k steps every variant was still falling (charm fastest,
# -16 % in the last 2.5k steps vs -9 % for ckbd), so the 10k ranking may reflect speed of convergence. Same protocol at 60k for
# ckbd, charm and ar (~50 min GPU in total; charm_attn left out: 11 % behind at 10k and 14 min per 10k). Decision rule 1 is
# unchanged; it is applied to these runs. Starts after row I.
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; L1=runs/jgcodec_l0.05_s0/last.pth
log() { echo "$(date '+%F %T') $*"; }
until grep -q "queue_l2f_50k finished" logs/queue_l2f_50k.log 2>/dev/null; do sleep 300; done
for V in ckbd charm ar; do
  N=screen_${V}_60k_s0
  $PY tools/run_job.py --name $N -- $PY -m rawcodec.screen_entropy --l1 $L1 --data $PK --variant $V --out runs/$N \
      --iters 60000 --val-every 10000 --seed 0
  [ -f runs/$N/DONE ] && log "$N done" || log "$N did not finish"
done
log "queue_screen_60k finished"
