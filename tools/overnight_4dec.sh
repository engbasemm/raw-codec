#!/usr/bin/env bash
# Author-approved 4 Dec 2026 (night): queue the checkerboard run (lambda 2.0) behind the running L1 run (machine lock), then
# evaluate both on the VALIDATION split with real bitstreams (L1) and the bounded L2 layer vs the floor (eval_l2, JPEG XL coder).
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; VPY=~/venvs/paper2/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed
$PY tools/run_job.py --name ckbd_l2.0_s0 -- $PY -m rawcodec.train --model ckbd --data $PK --out runs/ckbd_l2.0_s0 \
    --iters 100000 --val-every 5000 --lmbda 2.0 --mu 0 --seed 0 --batch 8
for r in l1_lin_l0.05_s0 ckbd_l2.0_s0; do
  [ -f runs/$r/DONE ] || { echo "$(date '+%F %T') $r not done, skip eval"; continue; }
  $PY tools/run_job.py --name eval_$r -- $PY -m rawcodec.eval_l1 --ckpt runs/$r/last.pth --data $PK --out runs/$r/eval_val --split val
  OMP_NUM_THREADS=4 nice -n 15 $VPY -I tools/eval_l2.py --data $PK --l1 runs/$r/eval_val --out runs/$r/eval_val/l2_summary
done
echo "$(date '+%F %T') overnight_4dec finished"
