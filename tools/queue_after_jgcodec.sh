#!/usr/bin/env bash
# 4 Dec 2026 (author approved): after the JointGAD codec pre-training (jgcodec_l0.05_s0) finishes:
#   1) its L1 on the val crops with real bitstreams (eval_l1) + JPEG XL L2 vs the floor (eval_l2)
#   2) spatial L2 on that L1, 20k steps, then the real-bitstream comparison with the floor (eval_l2_learned)
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; VPY=~/venvs/paper2/bin/python
log() { echo "$(date '+%F %T') $*"; }
until grep -q "queue_4dec_afternoon finished" logs/queue_4dec_afternoon.log 2>/dev/null; do sleep 300; done
L1=jgcodec_l0.05_s0
[ -f runs/$L1/DONE ] || { log "$L1 did not finish; nothing done"; exit 0; }
$PY tools/run_job.py --name eval_$L1 -- $PY -m rawcodec.eval_l1 --ckpt runs/$L1/last.pth --data $PK --out runs/$L1/eval_val --split val
OMP_NUM_THREADS=4 nice -n 15 $VPY -I tools/eval_l2.py --data $PK --l1 runs/$L1/eval_val --out runs/$L1/eval_val/l2_summary
log "$L1 L1 + JPEG XL L2 evaluated"
N=l2sp_on_${L1}_s0
$PY tools/run_job.py --name $N -- $PY -m rawcodec.train_l2 --arch spatial --l1 runs/$L1/last.pth --data $PK --out runs/$N \
    --iters 20000 --val-every 5000 --seed 0
if [ -f runs/$N/DONE ]; then
  $PY tools/run_job.py --name eval_$N -- $PY -m rawcodec.eval_l2_learned --l2 runs/$N/last.pth --data $PK \
      --l1-eval runs/$L1/eval_val --floor runs/$L1/eval_val/l2_summary.json --out runs/$N/eval_val
  log "$N evaluated"
else log "$N did not finish"; fi
log "queue_after_jgcodec finished"
