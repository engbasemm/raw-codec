#!/usr/bin/env bash
# 4 Dec 2026 (night, author asleep; under the 1-hour rule): after overnight_4dec.sh, a short learned-L2 run (20k it) on the
# checkerboard L1, then L1 + learned L2 vs the floor on the VALIDATION files (real bitstreams, bound asserted). Test split untouched.
set -u
cd "$(dirname "$0")/.."
until grep -q "overnight_4dec finished" logs/overnight_4dec.log; do sleep 120; done
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; L1=ckbd_l2.0_s0
[ -f runs/$L1/DONE ] && [ -f runs/$L1/eval_val/l1.json ] || { echo "$(date '+%F %T') $L1 not ready, stop"; exit 0; }
$PY tools/run_job.py --name l2_on_${L1}_s0 -- $PY -m rawcodec.train_l2 --l1 runs/$L1/last.pth --data $PK \
    --out runs/l2_on_${L1}_s0 --iters 20000 --val-every 5000 --seed 0
[ -f runs/l2_on_${L1}_s0/DONE ] || { echo "$(date '+%F %T') L2 run did not finish"; exit 0; }
$PY tools/run_job.py --name eval_l2_on_${L1} -- $PY -m rawcodec.eval_l2_learned --l2 runs/l2_on_${L1}_s0/last.pth --data $PK \
    --l1-eval runs/$L1/eval_val --floor runs/$L1/eval_val/l2_summary.json --out runs/l2_on_${L1}_s0/eval_val
echo "$(date '+%F %T') overnight_4dec_l2 finished"
