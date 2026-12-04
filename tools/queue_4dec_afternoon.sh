#!/usr/bin/env bash
# 4 Dec 2026, afternoon (author approved: "queue 1 and 2"). One job at a time through run_job (machine lock, thermal watchdog).
#   2) spatial L2 on the cheap L1, 50k steps (run A had 20k), then real-bitstream comparison with the floor on the val crops
#   1) RAW-JointGAD codec pre-training (MuZone4 + stem + latent codec), lambda 0.05, 50k steps, on raw.pixls.us crops
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; L1=l1_lin_l0.05_s0
log() { echo "$(date '+%F %T') $*"; }
N=l2sp_on_${L1}_50k_s0
$PY tools/run_job.py --name $N -- $PY -m rawcodec.train_l2 --arch spatial --l1 runs/$L1/last.pth --data $PK --out runs/$N \
    --iters 50000 --val-every 10000 --seed 0
if [ -f runs/$N/DONE ]; then
  $PY tools/run_job.py --name eval_$N -- $PY -m rawcodec.eval_l2_learned --l2 runs/$N/last.pth --data $PK \
      --l1-eval runs/$L1/eval_val --floor runs/$L1/eval_val/l2_summary.json --out runs/$N/eval_val
  log "$N evaluated"
else log "$N did not finish"; fi
N=jgcodec_l0.05_s0
$PY tools/run_job.py --name $N -- $PY -m rawcodec.train_jointgad_codec --data $PK --out runs/$N --lmbda 0.05 --iters 50000 \
    --val-every 5000 --seed 0
[ -f runs/$N/DONE ] && log "$N finished" || log "$N did not finish"
log "queue_4dec_afternoon finished"
